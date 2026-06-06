from pathlib import Path
import csv
import inspect
import json
import os
import re
import time
from threading import Event, Lock, Condition
from typing import Any, Dict, List, Optional


def load_model_config(
    config_file: str | Path,
    model_name: str,
) -> dict:
    config_path = Path(config_file)
    all_configs = json.loads(config_path.read_text(encoding="utf-8"))

    if model_name not in all_configs:
        raise KeyError(f"Model config '{model_name}' not found")

    return all_configs[model_name]


def _env_or_cfg(
    cfg: Dict[str, Any],
    key: str,
    env_name: str,
    default: Any = None,
) -> Any:
    value = os.environ.get(env_name)
    if value not in {None, ""}:
        return value
    return cfg.get(key, default)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


class Qwen3527BVllmDeployer:

    _runtime_lock = Lock()
    _generate_lock = Lock()
    _raw_log_lock = Lock()
    _batch_condition = Condition(Lock())
    _pending_requests: List[Dict[str, Any]] = []
    _batch_leader_active = False
    _runtime_key: Optional[tuple] = None
    _runtime: Optional[Dict[str, Any]] = None

    _THINK_BLOCK_RE = re.compile(
        r"<think>\s*(.*?)\s*</think>",
        re.IGNORECASE | re.DOTALL,
    )

    def __init__(self, config_file: str | Path):
        cfg = load_model_config(config_file, "qwen3.5-27b")

        self.model_name = cfg.get("model", "qwen3.5-27b")
        self.model_path = (
            cfg.get("model_path")
            or os.environ.get("QWEN35_27B_MODEL_PATH")
            or os.environ.get("MODEL_PATH")
        )
        if not self.model_path:
            raise ValueError(
                "qwen3.5-27b requires 'model_path' in llm_config.json "
                "or QWEN35_27B_MODEL_PATH/MODEL_PATH in the environment."
            )

        self.temperature = cfg.get("temperature", 0.0)
        self.top_p = cfg.get("top_p", 0.9)
        self.seed = cfg.get("seed")
        self.max_tokens = int(_env_or_cfg(cfg, "max_tokens", "VLLM_MAX_TOKENS", 10000))
        self.enable_thinking = _as_bool(cfg.get("enable_thinking", True))
        self.return_final_only = _as_bool(cfg.get("return_final_only", True))
        self.image_resized_height = cfg.get("image_resized_height")
        self.image_resized_width = cfg.get("image_resized_width")
        self.raw_output_csv_path = cfg.get("raw_output_csv_path")
        self.batch_size = max(
            1,
            int(
                _env_or_cfg(
                    cfg,
                    "batch_size",
                    "QWEN35_27B_BATCH_SIZE",
                    1,
                )
            ),
        )
        self.batch_wait_seconds = max(
            0.0,
            float(
                _env_or_cfg(
                    cfg,
                    "batch_wait_seconds",
                    "QWEN35_27B_BATCH_WAIT_SECONDS",
                    0.0,
                )
            ),
        )

        self.tensor_parallel_size = int(
            _env_or_cfg(cfg, "tensor_parallel_size", "VLLM_TENSOR_PARALLEL_SIZE", 1)
        )
        self.gpu_memory_utilization = float(
            _env_or_cfg(
                cfg,
                "gpu_memory_utilization",
                "VLLM_GPU_MEMORY_UTILIZATION",
                0.82,
            )
        )
        self.max_model_len = int(
            _env_or_cfg(cfg, "max_model_len", "VLLM_MAX_MODEL_LEN", 20000)
        )
        self.max_num_seqs = int(
            _env_or_cfg(cfg, "max_num_seqs", "VLLM_MAX_NUM_SEQS", 1)
        )
        self.max_num_batched_tokens = int(
            _env_or_cfg(
                cfg,
                "max_num_batched_tokens",
                "VLLM_MAX_NUM_BATCHED_TOKENS",
                self.max_model_len,
            )
        )
        self.dtype = str(_env_or_cfg(cfg, "dtype", "VLLM_DTYPE", "bfloat16"))

        runtime = self._get_runtime()
        self.llm = runtime["llm"]
        self.tokenizer = runtime["tokenizer"]
        self.processor = runtime.get("processor")

    def _runtime_config_key(self) -> tuple:
        return (
            str(Path(self.model_path).expanduser()),
            self.tensor_parallel_size,
            self.gpu_memory_utilization,
            self.max_model_len,
            self.max_num_seqs,
            self.max_num_batched_tokens,
            self.dtype,
        )

    def _get_runtime(self) -> Dict[str, Any]:
        runtime_key = self._runtime_config_key()

        with self._runtime_lock:
            if (
                self.__class__._runtime is not None
                and self.__class__._runtime_key == runtime_key
            ):
                return self.__class__._runtime

            from transformers import AutoTokenizer
            try:
                from transformers import AutoProcessor
            except ImportError:
                AutoProcessor = None
            from vllm import LLM

            model_path = str(Path(self.model_path).expanduser())
            print(f"[Qwen3.5-27B] Loading local vLLM model: {model_path}")
            print(
                "[Qwen3.5-27B] "
                f"tp={self.tensor_parallel_size}, "
                f"gpu_memory_utilization={self.gpu_memory_utilization}, "
                f"max_model_len={self.max_model_len}, "
                f"max_num_seqs={self.max_num_seqs}, "
                f"max_num_batched_tokens={self.max_num_batched_tokens}, "
                f"query_batch_size={self.batch_size}, "
                f"batch_wait_seconds={self.batch_wait_seconds}, "
                f"dtype={self.dtype}"
            )

            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            processor = None
            if AutoProcessor is not None:
                try:
                    processor = AutoProcessor.from_pretrained(
                        model_path,
                        trust_remote_code=True,
                        local_files_only=True,
                    )
                except Exception as exc:
                    print(f"[Qwen3.5-27B] AutoProcessor load skipped: {exc}")

            llm = LLM(
                model=model_path,
                tensor_parallel_size=self.tensor_parallel_size,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_model_len=self.max_model_len,
                max_num_seqs=self.max_num_seqs,
                max_num_batched_tokens=self.max_num_batched_tokens,
                dtype=self.dtype,
                trust_remote_code=True,
            )

            self.__class__._runtime_key = runtime_key
            self.__class__._runtime = {
                "llm": llm,
                "tokenizer": tokenizer,
                "processor": processor,
            }
            print("[Qwen3.5-27B] Local vLLM model loaded.")
            return self.__class__._runtime

    def _build_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not images:
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        user_content: List[Dict[str, Any]] = []
        for image_path in images:
            resolved_path = Path(image_path).expanduser().resolve()
            if not resolved_path.exists():
                raise FileNotFoundError(resolved_path)
            image_item: Dict[str, Any] = {
                "type": "image",
                "image": str(resolved_path),
            }
            if self.image_resized_height is not None:
                image_item["resized_height"] = int(self.image_resized_height)
            if self.image_resized_width is not None:
                image_item["resized_width"] = int(self.image_resized_width)
            user_content.append(image_item)

        user_content.append({
            "type": "text",
            "text": user_prompt,
        })

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _build_prompt_from_messages(
        self,
        messages: List[Dict[str, Any]],
    ) -> str:
        template_owner = self.processor or self.tokenizer

        try:
            return template_owner.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return template_owner.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _build_vllm_input(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None,
    ) -> str | Dict[str, Any]:
        messages = self._build_messages(system_prompt, user_prompt, images)
        prompt = self._build_prompt_from_messages(messages)

        if not images:
            return prompt

        if self.processor is None:
            raise RuntimeError(
                "Qwen3.5-27B image input requires transformers AutoProcessor."
            )

        from qwen_vl_utils import process_vision_info

        vision_info = process_vision_info(messages)
        if len(vision_info) == 3:
            image_inputs, video_inputs, mm_kwargs = vision_info
        else:
            image_inputs, video_inputs = vision_info
            mm_kwargs = {}

        multi_modal_data: Dict[str, Any] = {}
        if image_inputs:
            multi_modal_data["image"] = image_inputs
        if video_inputs:
            multi_modal_data["video"] = video_inputs

        vllm_input: Dict[str, Any] = {
            "prompt": prompt,
            "multi_modal_data": multi_modal_data,
        }
        if mm_kwargs:
            vllm_input["mm_processor_kwargs"] = mm_kwargs
        return vllm_input

    def _sampling_params(self):
        from vllm import SamplingParams

        kwargs: Dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            kwargs["seed"] = int(self.seed)
        return SamplingParams(**kwargs)

    @classmethod
    def _split_reasoning(cls, raw_text: str) -> tuple[Optional[str], str]:
        start_tag = "<think>"
        closing_tag = "</think>"
        lower_text = raw_text.lower()

        if closing_tag not in lower_text:
            raise RuntimeError(
                "Qwen3.5-27B output did not contain </think>; "
                "reasoning may be truncated."
            )

        start_index = lower_text.find(start_tag)
        end_index = lower_text.rfind(closing_tag)
        final_start = end_index + len(closing_tag)

        if start_index >= 0 and start_index < end_index:
            reasoning = raw_text[start_index + len(start_tag):end_index].strip()
        else:
            reasoning = raw_text[:end_index].strip()

        final_text = raw_text[final_start:].strip()
        if not final_text:
            raise RuntimeError(
                "Qwen3.5-27B output contained </think> but no final answer."
            )

        return reasoning, final_text

    def _count_text_tokens(self, text: Optional[str]) -> int:
        if not text:
            return 0
        tokenized = self.tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )
        return len(tokenized["input_ids"])

    @staticmethod
    def _resolve_eval_context() -> tuple[str, str]:
        input_file = ""
        scenario_id = ""

        frame = inspect.currentframe()
        if frame is not None:
            frame = frame.f_back

        try:
            while frame is not None:
                locals_map = frame.f_locals

                if not input_file:
                    for name in ("merged_json_path", "json_file", "input_path"):
                        value = locals_map.get(name)
                        if value is not None:
                            input_file = str(value)
                            break

                if not scenario_id:
                    for name in ("scenario_id", "id", "scene_id"):
                        value = locals_map.get(name)
                        if value is not None and not callable(value):
                            scenario_id = str(value)
                            break

                if input_file and scenario_id:
                    break

                frame = frame.f_back
        finally:
            del frame

        return input_file, scenario_id

    def _append_raw_output_csv(
        self,
        raw_text: str,
        reasoning: Optional[str],
        final_text: Optional[str],
        eval_context: Optional[tuple[str, str]] = None,
    ) -> None:
        if not self.raw_output_csv_path:
            return

        csv_path = Path(self.raw_output_csv_path).expanduser()
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        input_file, scenario_id = eval_context or self._resolve_eval_context()

        with self._raw_log_lock:
            write_header = not csv_path.exists() or csv_path.stat().st_size == 0
            with csv_path.open("a", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "input_file",
                        "id",
                        "raw_text",
                        "reasoning",
                        "final_text",
                    ],
                )
                if write_header:
                    writer.writeheader()
                writer.writerow({
                    "input_file": input_file,
                    "id": scenario_id,
                    "raw_text": raw_text,
                    "reasoning": reasoning or "",
                    "final_text": final_text or "",
                })

    def _parse_and_log_output(
        self,
        raw_text: str,
        eval_context: Optional[tuple[str, str]] = None,
    ) -> tuple[str, Optional[str], str]:
        if not raw_text:
            raise RuntimeError("Qwen3.5-27B local vLLM returned empty text")

        try:
            reasoning, final_text = self._split_reasoning(raw_text)
        except Exception:
            self._append_raw_output_csv(
                raw_text=raw_text,
                reasoning=None,
                final_text=None,
                eval_context=eval_context,
            )
            raise

        self._append_raw_output_csv(
            raw_text=raw_text,
            reasoning=reasoning,
            final_text=final_text,
            eval_context=eval_context,
        )

        return raw_text, reasoning, final_text

    @classmethod
    def _run_request_batch(cls, batch: List[Dict[str, Any]]) -> None:
        if not batch:
            return

        deployer = batch[0]["deployer"]
        vllm_inputs = [request["vllm_input"] for request in batch]
        sampling_params = deployer._sampling_params()

        try:
            print(f"[Qwen3.5-27B] Running vLLM batch size={len(batch)}")
            with cls._generate_lock:
                outputs = deployer.llm.generate(
                    vllm_inputs,
                    sampling_params=sampling_params,
                )

            if len(outputs) != len(batch):
                raise RuntimeError(
                    "Qwen3.5-27B local vLLM returned "
                    f"{len(outputs)} outputs for {len(batch)} inputs"
                )

            for request, output in zip(batch, outputs):
                if not output.outputs:
                    raise RuntimeError(
                        "Qwen3.5-27B local vLLM returned empty outputs"
                    )

                raw_text = (output.outputs[0].text or "").strip()
                request["result"] = request["deployer"]._parse_and_log_output(
                    raw_text=raw_text,
                    eval_context=request["eval_context"],
                )
        except Exception as exc:
            for request in batch:
                request["error"] = exc
        finally:
            for request in batch:
                request["event"].set()

    def _submit_batched_request(
        self,
        vllm_input: str | Dict[str, Any],
        eval_context: tuple[str, str],
    ) -> tuple[str, Optional[str], str]:
        request: Dict[str, Any] = {
            "deployer": self,
            "vllm_input": vllm_input,
            "eval_context": eval_context,
            "event": Event(),
            "result": None,
            "error": None,
        }

        is_leader = False
        with self._batch_condition:
            self._pending_requests.append(request)
            if not self.__class__._batch_leader_active:
                self.__class__._batch_leader_active = True
                is_leader = True
            self._batch_condition.notify_all()

        if is_leader:
            self._serve_pending_batches()

        request["event"].wait()

        if request["error"] is not None:
            raise request["error"]

        result = request["result"]
        if result is None:
            raise RuntimeError("Qwen3.5-27B batch request finished without a result")
        return result

    def _serve_pending_batches(self) -> None:
        while True:
            with self._batch_condition:
                deadline = time.monotonic() + self.batch_wait_seconds
                while (
                    len(self._pending_requests) < self.batch_size
                    and self.batch_wait_seconds > 0
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._batch_condition.wait(timeout=remaining)

                batch = self._pending_requests[:self.batch_size]
                del self._pending_requests[:len(batch)]
                self.__class__._batch_leader_active = False

            self._run_request_batch(batch)

            with self._batch_condition:
                if (
                    not self._pending_requests
                    or self.__class__._batch_leader_active
                ):
                    return
                self.__class__._batch_leader_active = True

    def _generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None,
    ) -> tuple[str, Optional[str], str]:
        vllm_input = self._build_vllm_input(system_prompt, user_prompt, images)
        eval_context = self._resolve_eval_context()
        return self._submit_batched_request(vllm_input, eval_context)

    def query(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[str]] = None,
    ) -> str:
        raw_text, _, final_text = self._generate(system_prompt, user_prompt, images)
        if self.return_final_only:
            return final_text
        return raw_text
