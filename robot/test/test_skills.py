"""skills 的結構：tool 表、給模型的 # Skills 說明、模型回答的欄位，都從 robot/skills/*.py 自動產生。

執行：uv run python -m robot.test.test_skills
"""
from robot.agent import CONTROL, OperatorAction, load_rules
from robot.skills import CATALOG, MOVING_TOOLS, SKILLS, skills_guide

EXPECTED = {"navigation": ["go_to_place", "turn", "go_to_pose"], "objects": ["look_for", "go_to_object"],
            "vision": ["look"], "localization": ["where_am_i", "relocalize"],
            "people": ["list_people", "find_person", "follow_person"],
            "memory": ["remember_here", "recall", "list_patrol_runs", "recall_patrol"],
            "patrol": ["patrol"],
            "schedule": ["schedule_task", "list_schedules", "pause_schedule", "resume_schedule", "delete_schedule"]}

got = {cls.name: [t.name for t in cls.tool_specs()] for cls in SKILLS}
assert got == EXPECTED, got
assert set(MOVING_TOOLS) == {"go_to_place", "go_to_pose", "turn", "go_to_object", "relocalize", "follow_person",
                            "patrol"}
print(f"  ✅ {len(SKILLS)} 個 skill、{len(CATALOG)} 個 tool，其中 {len(MOVING_TOOLS)} 個會讓車子動")

guide = skills_guide()
for cls in SKILLS:
    assert f"(`{cls.name}`)" in guide
for name, t in CATALOG.items():
    assert f"`{t.signature()}`" in guide, name
assert "`go_to_pose(x, y, yaw_deg?)` — MOVES the robot" in guide
assert "`list_people()` — does not move" in guide
text, _ = load_rules("robot/AGENT.md")
assert text.index("## Moving") < text.index("\n# Skills\n") < text.index("Positions you can return to")
print("  ✅ 給模型的規則 = AGENT.md（共用）＋ # Skills（每個 skill 的規則和 tools，含會不會動）")

skill_field = OperatorAction.model_fields["skill"].annotation.__args__
assert set(skill_field) == set(CATALOG) | set(CONTROL)
assert OperatorAction.model_fields["object"].description.startswith("look_for / go_to_object:")
a = OperatorAction(skill="go_to_pose", x=1.0, y=2.0, reason="t")
assert a.yaw_deg is None and a.place is None
print("  ✅ 模型回答的欄位從 tool 參數產生（同名參數共用，例如 object）")
print("全部通過")
