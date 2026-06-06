from pathlib import Path
import json
import re
import time
from threading import Lock
from typing import Dict, Any, Optional, List
import sys


current_file_dir = Path(__file__).resolve().parent
parent_dir = current_file_dir.parent
sys.path.append(str(parent_dir))

from llm.gpt_54 import GPT54Deployer
from llm.qwen35_27b_vllm import Qwen3527BVllmDeployer
from llm.gemini_3_1_pro import Gemini31ProDeployer


_ERROR_LOG_LOCK = Lock()

def append_error_log(log_path: Path, record: dict):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with _ERROR_LOG_LOCK:
        if log_path.exists():
            try:
                data = json.loads(log_path.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    data = []
            except:
                data = []
        else:
            data = []

        data.append(record)

        log_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )


def copy_parse_info(parse_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(parse_info, dict):
        return {
            "parse_mode": "unknown",
            "is_extracted_json": False,
        }
    return dict(parse_info)

class AgentInterviewer:
    _DEPLOYER_REGISTRY = {
        "qwen3.5-27b": Qwen3527BVllmDeployer,
        "gemini-3.1-pro" : Gemini31ProDeployer,
        "gemini-3.1-pro-preview" : Gemini31ProDeployer,
        "gpt-5.4": GPT54Deployer,
    }
    _ALLOWED_ACHIEVEMENTS = {
        "Achieved",
        "Partially Achieved",
        "Not Achieved",
    }

    def __init__(self, config_file: str | Path, error_log_path: Optional[str | Path] = None):
        self.config_path = Path(config_file)
        self.error_log_path = Path(error_log_path) if error_log_path else Path("error_logs.json")
        self.last_parse_info: Dict[str, Any] = {
            "parse_mode": "not_started",
            "is_extracted_json": False,
        }

    @staticmethod
    def _extract_code_fence_blocks(text: str) -> List[tuple[str, str]]:
        candidates = []
        pattern = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
        for match in pattern.finditer(text):
            block = match.group(1).strip()
            if block:
                candidates.append(("code_fence", block))
        return candidates

    @staticmethod
    def _extract_balanced_json_objects(text: str) -> List[tuple[str, str]]:
        candidates = []
        start_index = None
        depth = 0
        in_string = False
        escape = False

        for idx, char in enumerate(text):
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
                continue

            if char == "{":
                if depth == 0:
                    start_index = idx
                depth += 1
            elif char == "}":
                if depth == 0:
                    continue
                depth -= 1
                if depth == 0 and start_index is not None:
                    candidate = text[start_index: idx + 1].strip()
                    if candidate:
                        candidates.append(("balanced_braces", candidate))
                    start_index = None

        return candidates

    def _extract_json_candidates(self, raw_output: str) -> List[tuple[str, str]]:
        candidates: List[tuple[str, str]] = []
        seen = set()

        def add_candidate(method: str, candidate: str) -> None:
            normalized = candidate.strip()
            if not normalized or normalized in seen:
                return
            seen.add(normalized)
            candidates.append((method, normalized))

        add_candidate("raw_output", raw_output)

        for method, candidate in self._extract_code_fence_blocks(raw_output):
            add_candidate(method, candidate)

        for method, candidate in self._extract_balanced_json_objects(raw_output):
            add_candidate(method, candidate)

        return candidates

    def _matches_goal_schema(self, parsed: Any) -> bool:
        if not isinstance(parsed, dict) or not parsed:
            return False

        for character_info in parsed.values():
            if not isinstance(character_info, dict):
                return False

            goals = character_info.get("goals")
            if not isinstance(goals, dict) or not goals:
                return False

            for goal_info in goals.values():
                if isinstance(goal_info, str):
                    if goal_info not in self._ALLOWED_ACHIEVEMENTS:
                        return False
                    continue

                if not isinstance(goal_info, dict):
                    return False

                achievement = goal_info.get("goal_achievement")
                if achievement not in self._ALLOWED_ACHIEVEMENTS:
                    return False

                reasoning = goal_info.get("reasoning")
                if reasoning is not None and not isinstance(reasoning, str):
                    return False

        return True

    def _parse_json_response(self, raw_output: str) -> Dict[str, Any]:
        try:
            parsed = json.loads(raw_output)
            self.last_parse_info = {
                "parse_mode": "direct_json",
                "is_extracted_json": False,
            }
            return parsed
        except json.JSONDecodeError as direct_error:
            parsed_candidates: List[tuple[str, Any]] = []

            for method, candidate in self._extract_json_candidates(raw_output):
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    continue

                if self._matches_goal_schema(parsed):
                    self.last_parse_info = {
                        "parse_mode": "extracted_json",
                        "is_extracted_json": True,
                        "extraction_method": method,
                        "matched_schema": "goal_judgment",
                    }
                    return parsed

                parsed_candidates.append((method, parsed))

            if parsed_candidates:
                method, parsed = parsed_candidates[0]
                self.last_parse_info = {
                    "parse_mode": "extracted_json",
                    "is_extracted_json": True,
                    "extraction_method": method,
                    "matched_schema": "generic_json",
                }
                return parsed

            self.last_parse_info = {
                "parse_mode": "json_parse_failed",
                "is_extracted_json": False,
            }
            raise ValueError({
                "stage": "json_parse",
                "message": str(direct_error),
                "raw_output": raw_output
            })

    def interview_agent(
        self,
        agent_name: str,
        interview_system_prompt: str,
        question_prompt: str,
        images: Optional[List[str]] = None,
    ) -> Dict[str, Any]:

        if agent_name not in self._DEPLOYER_REGISTRY:
            raise ValueError(
                f"Unsupported agent '{agent_name}'. "
                f"Available agents: {list(self._DEPLOYER_REGISTRY.keys())}"
            )

        deployer_cls = self._DEPLOYER_REGISTRY[agent_name]
        deployer = deployer_cls(self.config_path)

        raw_output = None
        self.last_parse_info = {
            "parse_mode": "not_started",
            "is_extracted_json": False,
        }

        try:
            raw_output = deployer.query(
                system_prompt=interview_system_prompt,
                user_prompt=question_prompt,
                images=images,
            )
        except Exception as e:
            raise RuntimeError({
                "stage": "llm_call",
                "message": str(e),
               "raw_output": None
            })


        return self._parse_json_response(raw_output)
    def safe_interview(
        self,
        *,
        agent_name: str,
        interview_system_prompt: str,
        question_prompt: str,
        images: Optional[List[str]] = None,
        max_retries: int = 3,
    ) -> Dict[str, Any]:

        last_error = None

        for attempt in range(max_retries):

            try:
                return self.interview_agent(
                    agent_name=agent_name,
                    interview_system_prompt=interview_system_prompt,
                    question_prompt=question_prompt,
                    images=images,
                )

            except Exception as e:

                last_error = e
                attempt_id = attempt + 1

                print(
                    f"[AgentInterviewer] Attempt {attempt_id}/{max_retries} "
                    f"failed for model '{agent_name}': {e}"
                )


                if attempt == max_retries - 1:
                    error_info = {}
                    if isinstance(e, RuntimeError) or isinstance(e, ValueError):
                        if isinstance(e.args[0], dict):
                            error_info = e.args[0]

                    log_record = {
                    "agent_name": agent_name,
                    "error_type": type(e).__name__,
                    "stage": error_info.get("stage", "unknown"),
                    "error_message": error_info.get("message", str(e)),
                    "raw_output": error_info.get("raw_output"),
                    "retry_attempts": attempt_id,
                    "used_images": images is not None,
                    "timestamp": time.time()
                    }
                    append_error_log(self.error_log_path, log_record)

                    return {
                    "error": True,
                    "error_type": log_record["error_type"],
                    "stage": log_record["stage"],
                    "error_message": log_record["error_message"],
                    "retry_attempts": attempt_id,
                    "agent_name": agent_name,
                    }
                sleep_time = 2 ** attempt
                print(f"[AgentInterviewer] Retrying in {sleep_time}s...")
                time.sleep(sleep_time)
        return {
            "error": True,
            "error_type": type(last_error).__name__,
            "error_message": str(last_error),
            "retry_attempts": max_retries,
            "used_images": images is not None,
            "agent_name": agent_name,
        }

