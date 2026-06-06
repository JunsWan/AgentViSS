from pathlib import Path

DIALOGUE_PROMPT_CONFIGS = {
    "Information-seeking": {
        "conflict_consistency": """   - In information-seeking dialogue, participants take on asymmetrical but cooperative roles: the questioner seeks information that only the respondent can provide, and the respondent is obligated to supply clear and helpful answers.""",
        "role_necessity": """   - Questioner: Initiates the dialogue to obtain information that they cannot access independently;
   - Answerer: Provides the information required by the questioner;
   - Removing either role weakens the logical foundation of the interaction."""
    },
    "Inquiry": {
        "conflict_consistency": """   - Inquiry dialogue is a cooperative form of argumentation aimed at determining whether a proposition can be definitively proven or shown to be unprovable, through systematic collection and organization of evidence from both sides.""",
        "role_necessity": """   - Inquirer: Actively drives the progress of the inquiry process;
   - Removing this role destabilizes the entire inquiry process."""
    },
    "Deliberation": {
        "conflict_consistency": """   - Deliberation dialogue is a form of practical reasoning where participants discuss and compare alternative courses of action to reach an agreement on a jointly implementable policy or decision.""",
        "role_necessity": """   - Deliberators: Address practical problems or action choices and decide on appropriate courses of action;
   - Removing these roles reduces the legitimacy of the decision-making process."""
    },
    "Persuasion": {
        "conflict_consistency": """   - Persuasion dialogue is a goal-oriented interaction where participants hold opposing propositions and attempt to change each other’s commitments through rational argumentation (rather than information exchange or joint problem-solving).""",
        "role_necessity": """   - Proponent: Puts forward and defends a clear thesis;
   - Respondent: Rejects or doubts the Proponent’s thesis;
   - Removing either role collapses the persuasive structure of the dialogue."""
    },
    "Negotiation": {
        "conflict_consistency": """   - Negotiation dialogue uses argumentation instrumentally to reach a mutually acceptable deal over resources or values, with the truth or falsity of propositions playing only a secondary role.""",
        "role_necessity": """   - Negotiators: Hold their own interests and exchange resources or concessions to reach an agreement;
   - Removing these roles destabilizes the bargaining process."""
    },
    "Eristic": {
        "conflict_consistency": """   - Eristic dialogue is a highly adversarial interaction where argumentation is subordinated to the goal of verbal victory, often involving aggressive tactics and fallacies with little regard for truth, justification, or collective resolution.""",
        "role_necessity": """   - Quarrellers: Treat the dialogue as adversarial conflict, pursuing verbal victory and emotional release;
   - Removing these roles weakens the confrontational dynamic of the interaction."""
    }
}

scenario_build_output_dir = Path("outputs/scenario_goal_build/build_background")


rebuild_description_BDI_input_file = Path(
    "examples/scenario_goal_build/scenario_expression/medium/data.json"
)
rebuild_description_BDI_output_file = Path(
    "outputs/scenario_goal_build/scenario_BDI/medium/data.json"
)
rebuild_description_BDI_output_raw = Path(
    "outputs/scenario_goal_build/raw/BDI_medium_data_qc.json"
)


build_three_tasks_input_file = Path(
    "outputs/scenario_goal_build/scenario_BDI/medium/data.json"
)
build_three_tasks_output_file = Path(
    "outputs/scenario_goal_build/scenario_three_tasks/medium/data.json"
)
build_three_tasks_output_raw = Path(
    "outputs/scenario_goal_build/raw/three_tasks_medium_data.json"
)


build_interaction_outcome_input_file = Path(
    "outputs/scenario_goal_build/scenario_three_tasks/medium/data.json"
)
build_interaction_outcome_output_file = Path(
    "outputs/scenario_goal_build/scenario_interaction_outcome/medium/data.json"
)
build_interaction_outcome_raw = Path(
    "outputs/scenario_goal_build/raw/interaction_outcome_medium_data.json"
)
