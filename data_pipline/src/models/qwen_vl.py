import os
import torch
from typing import List, Dict, Any
from PIL import Image
import json

from vllm import LLM, SamplingParams
from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration
from qwen_vl_utils import process_vision_info


class QwenVL:
    """
    Official HuggingFace inference path for single requests.
    Suitable for character action, behavioral space, and logic validation stages.
    """

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 512,
        use_flash_attn: bool = False,
    ):
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens

        if use_flash_attn:
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
            )
        else:
            self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
                model_path,
                dtype="auto",
                device_map="auto",
            )

        self.processor = AutoProcessor.from_pretrained(model_path)

    def response(self, prompt: str, image_path: str) -> str:
        """
        Single-image, single-prompt inference.
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path,  # Local path or URL; HF handles it automatically.
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ]

        # === Official standard input preparation ===
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Move inputs to the model device.
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # === Inference ===
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )

        # === Remove prompt tokens from generated output ===
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        return output_text[0]



class QwenVL_VLLM:
    def __init__(
        self,
        model_path: str,
        gpu_memory_utilization: float = 0.72,
        max_model_len: int = 30000,
        max_num_seqs: int = 2,
        dtype: str = "bfloat16",
        temperature: float = 0.4,
        top_p: float = 0.9,
        max_tokens: int = 15000,
    ):
        # ===== vLLM must be configured as early as possible =====
        #os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        self.model_path = model_path
        self.gpu_count = max(1, torch.cuda.device_count())
        print(f"Available GPU count: {self.gpu_count}")

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=self.gpu_count,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            dtype=dtype,
            enable_expert_parallel="A3B" in model_path,
        )

        self.processor = AutoProcessor.from_pretrained(model_path)

        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

 
    # =========================================================
    # Build messages with image and text.
    # =========================================================
    @staticmethod
    def build_messages(prompt: str, image_paths: List[str], target_size: int = 448):
        contents = []

        for idx, p in enumerate(image_paths, start=1):
            img = Image.open(p).convert("RGB")
            img.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)

            w, h = img.size
            if w != h:
                canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
                offset = ((target_size - w) // 2, (target_size - h) // 2)
                canvas.paste(img, offset)
                img = canvas

            contents.append({
                "type": "image",
                "image": img,
                "name": f"image_{idx}.jpg",
            })

        contents.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": contents}]

    # =========================================================
    # vLLM input format.
    # =========================================================
    def _prepare_inputs(self, messages: List[Dict[str, Any]]):
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            return_dict=True,
        )

        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=self.processor.image_processor.patch_size,
            return_video_kwargs=True,
            return_video_metadata=False,
        )

        mm_data = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs

        return {
            "prompt": prompt,
            "multi_modal_data": mm_data,
            "mm_processor_kwargs": video_kwargs,
        }

    # =========================================================
    # Single-request inference.
    # =========================================================
    def response(self, prompt: str, images: List[str]) -> str | None:
        messages = self.build_messages(prompt, images)
        inputs = [self._prepare_inputs(messages)]

        outputs = self.llm.generate(inputs, sampling_params=self.sampling_params)
        if not outputs or not outputs[0].outputs:
            return None
        return outputs[0].outputs[0].text.strip()

    # =========================================================
    # Batch inference: pass all requests at once.
    # =========================================================
    def response_batch(
        self,
        prompts: List[str],
        images_list: List[List[str]],
    ) -> List[str | None]:
        assert len(prompts) == len(images_list)

        inputs_all = []
        for prompt, images in zip(prompts, images_list):
            messages = self.build_messages(prompt, images)
            inputs_all.append(self._prepare_inputs(messages))

        outputs = self.llm.generate(inputs_all, sampling_params=self.sampling_params)

        results = []
        for out in outputs:
            if out.outputs and out.outputs[0].text:
                results.append(safe_parse_json(out.outputs[0].text.strip()))
            else:
                results.append(None)
        return results


## JSON extraction helper
def safe_parse_json(text: str):
    """
    Extract the complete JSON after <think> from model_output.
    Do not repair or infer content; strictly use the JSON after thinking text.
    """
    if not text:
        return None

    # Find the end of thinking text.
    think_end = text.rfind("</think>")
    if think_end == -1:
        # If there is no thinking text, find the first JSON object.
        start = text.find("{")
    else:
        # Start looking for JSON after the thinking text.
        start = text.find("{", think_end)

    if start == -1:
        print("[ERROR] JSON start not found")
        return None

    # Find the final closing brace of the JSON object.
    end = text.rfind("}")

    if end == -1 or end < start:
        print("[ERROR] JSON end not found")
        return None

    json_str = text[start:end+1].strip()

    try:
        return json.loads(json_str)
    except Exception:
        return json_str
