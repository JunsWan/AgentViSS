import itertools
import copy
import json
import os
import random
from pathlib import Path
from collections import defaultdict, deque

from src.config.paths import (
    BASE_SCENARIOS_ROOT,
    DEFAULT_BASE_SCENARIOS_ROOT,
    BENCHMARK_DATASET_ROOT,
    as_benchmarks_relative,
)


class personality_allocate:
    def __init__(self, base_root_dir=DEFAULT_BASE_SCENARIOS_ROOT):
        self.base_root_dir = Path(base_root_dir)
        # ---------------- Valid dialogue-role mapping ----------------
        self.dialogue_role_map = {
            "Information-seeking": {"Questioner", "Answerer"},
            "Inquiry": {"Inquirer"},
            "Deliberation": {"Deliberator"},
            "Persuasion": {"Proponent", "Respondent"},
            "Negotiation": {"Negotiator"},
            "Eristic": {"Quarreller"}
        }

        # ---------------- Role x forbidden personality ----------------
        self.role_forbidden_personality = {
            "Questioner": {"O1", "O2"},
            "Answerer": set(),
            "Inquirer": {"O1"},
            "Deliberator": set(),
            "Proponent": {"O1", "O2"},
            "Respondent": {"O1", "O2"},
            "Negotiator": {"R2"},
            "Quarreller": {"R2", "O1", "O2"}
        }

        # ---------------- Personality encoding ----------------
        self.personality_code2full = {
            "R1": "Resilient_Collaborating_Consistency",
            "R2": "Resilient_Compromising_Consistency",
            "O1": "Overcontrolled_Avoiding_Consistency",
            "O2": "Overcontrolled_Accommodating_Consistency",
            "U1": "Undercontrolled_Competing_Consistency"
        }

        self.all_personality_codes = list(self.personality_code2full.keys())

    # --------------------------------------------------
    def split_personality(self, full_name):
        parts = full_name.split("_")
        return {
            "personality": parts[0],
            "characteristics": parts[1],
            "expression style": parts[2] if len(parts) > 2 else ""
        }

    # --------------------------------------------------
    def _camp_available_personalities(self, camp_chars, character_roles):
        if not camp_chars:
            return list(self.personality_code2full.values())

        forbidden = set()
        for c in camp_chars:
            role = character_roles[c]
            forbidden |= self.role_forbidden_personality.get(role, set())

        return [
            self.personality_code2full[p]
            for p in self.all_personality_codes
            if p not in forbidden
        ]

    # --------------------------------------------------
    def allocate(self, base_json: dict, series_name="friends"):
        """
        Input one base.json record.
        Output a list of samples with personality assignments.
        """

        episode = int(base_json["episode"])
        scene = int(base_json["scene"])
        scenario = int(base_json["scenario"])
        dialogue_type = base_json["dialog_type"]
        character_roles = base_json["character_roles"]

        scene_folder = f"scene{scene:02d}_scenario{scenario:02d}"
        base_json_path = self.base_root_dir / str(episode) / scene_folder / "base.json"
        characters = list(character_roles.keys())

        # ---------- Valid / invalid roles ----------
        valid_roles = self.dialogue_role_map.get(dialogue_type, set())
        illegal_chars = {
            c: self.personality_code2full["O2"]
            for c, r in character_roles.items() if r not in valid_roles
        }

        valid_chars = [c for c in characters if c not in illegal_chars]

        # ---------- Camp partition ----------
        camps = {1: [], 2: []}
        if dialogue_type == "Information-seeking":
            camps[1] = [c for c in valid_chars if character_roles[c] == "Questioner"]
            camps[2] = [c for c in valid_chars if character_roles[c] == "Answerer"]
        elif dialogue_type == "Persuasion":
            camps[1] = [c for c in valid_chars if character_roles[c] == "Proponent"]
            camps[2] = [c for c in valid_chars if character_roles[c] == "Respondent"]
        else:
            mid = (len(valid_chars) + 1) // 2
            camps[1] = valid_chars[:mid]
            camps[2] = valid_chars[mid:]

        # ---------- Available personalities per camp ----------
        camp1_p = self._camp_available_personalities(camps[1], character_roles)
        camp2_p = self._camp_available_personalities(camps[2], character_roles)

        # ---------- Conflict-level indexer ----------
        risk_counter = {"high": 0, "medium": 0, "low": 0}
        results = []

        # ---------- Enumerate personality combinations ----------
        for p1, p2 in itertools.product(camp1_p, camp2_p):
            profile_str = illegal_chars.copy()
            for c in camps[1]:
                profile_str[c] = p1
            for c in camps[2]:
                profile_str[c] = p2

            # ---------- Conflict risk ----------
            u1 = self.personality_code2full["U1"]
            u1_camps = {
                idx for idx, cs in camps.items()
                if cs and profile_str[cs[0]] == u1
            }

            if len(u1_camps) == 2:
                risk = "high"
            elif len(u1_camps) == 1:
                risk = "medium"
            else:
                risk = "low"

            risk_counter[risk] += 1

            sample_id = (
                f"{series_name}_"
                f"{episode}{scene:02d}{scenario:02d}_"
                f"{risk}_{risk_counter[risk]:02d}"
            )

            source_scenario = (
                f"{series_name}_"
                f"{episode}{scene:02d}{scenario:02d}"
            )

            entry = {
                "id": sample_id,
                "source_scenario": source_scenario,
                "dialog_type": dialogue_type,
                "character_roles": character_roles,
                "conflict_risk": risk,
                "profile_characteristics": {
                    c: self.split_personality(p)
                    for c, p in profile_str.items()
                },
                "camp_personality": {
                    1: self.split_personality(p1),
                    2: self.split_personality(p2)
                },
                "base_json_path": as_benchmarks_relative(base_json_path)
            }


            results.append(entry)

        return results


def _take_balanced(
    scenario_pool,
    selected_ids,
    scenario_totals,
    target_count,
    rng,
):
    chosen = []
    if target_count <= 0:
        return chosen

    available = {
        scenario: deque(items)
        for scenario, items in scenario_pool.items()
        if items
    }

    while len(chosen) < target_count and available:
        scenario_order = list(available.keys())
        rng.shuffle(scenario_order)
        scenario_order.sort(
            key=lambda s: (scenario_totals[s], len(available[s]), s)
        )

        progressed = False
        for scenario in scenario_order:
            while available[scenario] and available[scenario][0]["id"] in selected_ids:
                available[scenario].popleft()

            if not available[scenario]:
                del available[scenario]
                continue

            item = available[scenario].popleft()
            selected_ids.add(item["id"])
            scenario_totals[scenario] += 1
            chosen.append(item)
            progressed = True

            if len(chosen) == target_count:
                break

        if not progressed:
            break

    return chosen


def _sample_single_risk(
    by_scenario_risk,
    risk,
    target_count,
    selected_ids,
    scenario_totals,
    rng,
):
    chosen = []
    if target_count <= 0:
        return chosen

    scenarios = list(by_scenario_risk.keys())
    rng.shuffle(scenarios)

    # First, make each scenario cover the current risk as much as possible.
    for scenario in scenarios:
        if len(chosen) >= target_count:
            break

        candidates = by_scenario_risk[scenario][risk]
        while candidates and candidates[0]["id"] in selected_ids:
            candidates.pop(0)

        if not candidates:
            continue

        item = candidates.pop(0)
        chosen.append(item)
        selected_ids.add(item["id"])
        scenario_totals[scenario] += 1

    remaining = target_count - len(chosen)
    if remaining <= 0:
        return chosen

    scenario_pool = {
        scenario: list(by_scenario_risk[scenario][risk])
        for scenario in by_scenario_risk
    }
    chosen.extend(
        _take_balanced(
            scenario_pool=scenario_pool,
            selected_ids=selected_ids,
            scenario_totals=scenario_totals,
            target_count=remaining,
            rng=rng,
        )
    )

    return chosen


def sample_personality_results(
    all_results,
    low_target=132,
    medium_target=128,
    keep_all_high=True,
    seed=42,
):
    rng = random.Random(seed)
    by_scenario_risk = defaultdict(lambda: defaultdict(list))
    scenario_totals = defaultdict(int)
    selected_ids = set()
    selected = []

    for item in all_results:
        scenario = item["source_scenario"]
        risk = item["conflict_risk"]
        by_scenario_risk[scenario][risk].append(item)

    for scenario in by_scenario_risk:
        for risk in ["low", "medium", "high"]:
            rng.shuffle(by_scenario_risk[scenario][risk])

    if keep_all_high:
        for scenario in sorted(by_scenario_risk.keys()):
            for item in by_scenario_risk[scenario]["high"]:
                if item["id"] in selected_ids:
                    continue
                selected.append(item)
                selected_ids.add(item["id"])
                scenario_totals[scenario] += 1

    selected.extend(
        _sample_single_risk(
            by_scenario_risk=by_scenario_risk,
            risk="medium",
            target_count=medium_target,
            selected_ids=selected_ids,
            scenario_totals=scenario_totals,
            rng=rng,
        )
    )
    selected.extend(
        _sample_single_risk(
            by_scenario_risk=by_scenario_risk,
            risk="low",
            target_count=low_target,
            selected_ids=selected_ids,
            scenario_totals=scenario_totals,
            rng=rng,
        )
    )

    return selected


def _count_by_risk(records):
    counts = {"low": 0, "medium": 0, "high": 0}
    for item in records:
        risk = item.get("conflict_risk")
        if risk in counts:
            counts[risk] += 1
    return counts


def run_personality_allocation(
    dialogue_type_json=None,
    base_root_dir=None,
    output_json_path=None,
    series_name="friends",
    low_target=132,
    medium_target=128,
    keep_all_high=True,
    seed=42,
):
    """
    dialogue_type_json:
        outputs/base_scenarios/dialogue_type_sampled_test.json

    base_root_dir:
        dataset_root/base_scenarios/scenario_collection

    output_json_path:
        dataset_root/benchmark_dataset/personality_output.json
    """

    if dialogue_type_json is None:
        dialogue_type_json = BASE_SCENARIOS_ROOT / "scenarios_2.json"
    if base_root_dir is None:
        base_root_dir = DEFAULT_BASE_SCENARIOS_ROOT
    if output_json_path is None:
        output_json_path = BENCHMARK_DATASET_ROOT / "personality_test_2.json"

    allocator = personality_allocate(base_root_dir=base_root_dir)
    all_results = []

    # ------------------------------------------------
    # 1. Read dialogue_type_sampled_test.json.
    # ------------------------------------------------
    with open(dialogue_type_json, "r", encoding="utf-8") as f:
        samples = json.load(f)

    print(f"Loaded {len(samples)} dialogue samples")

    # ------------------------------------------------
    # 2. Iterate over each test sample.
    # ------------------------------------------------
    for idx, item in enumerate(samples, 1):
        episode = item["episode"]
        scene = int(item["scene"])
        scenario = int(item["scenario"])

        # Build the base.json path.
        scene_folder = f"scene{scene:02d}_scenario{scenario:02d}"
        base_json_path = Path(base_root_dir) / str(episode) / scene_folder / "base.json"

        if not base_json_path.exists():
            print(f"[Skip] base.json not found: {base_json_path}")
            continue

        # ------------------------------------------------
        # 3. Read base.json.
        # ------------------------------------------------
        with open(base_json_path, "r", encoding="utf-8") as f:
            base_json = json.load(f)

        # ------------------------------------------------
        # 4. Personality assignment: one input record to multiple samples.
        # ------------------------------------------------
        results = allocator.allocate(
            base_json=base_json,
            series_name=series_name
        )

        all_results.extend(results)

        print(
            f"[{idx}/{len(samples)}] "
            f"episode={episode}, scene={scene}, scenario={scenario} "
            f"→ {len(results)} samples"
        )

    sampled_results = sample_personality_results(
        all_results=all_results,
        low_target=low_target,
        medium_target=medium_target,
        keep_all_high=keep_all_high,
        seed=seed,
    )

    # ------------------------------------------------
    # 5. Write the final sampled JSON list.
    # ------------------------------------------------
    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(sampled_results, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"Total generated samples: {len(all_results)}")
    print(f"Total sampled samples: {len(sampled_results)}")
    print(
        "Sampling targets: "
        f"high={'all' if keep_all_high else 0}, "
        f"medium={medium_target}, low={low_target}"
    )
    print(f"Generated risk distribution: {_count_by_risk(all_results)}")
    print(f"Sampled risk distribution: {_count_by_risk(sampled_results)}")
    print(f"Saved to: {output_json_path}")


if __name__ == "__main__":
    run_personality_allocation(
        series_name="friends"
    )
