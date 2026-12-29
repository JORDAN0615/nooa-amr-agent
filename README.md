# NOOA AMR Agent

A natural-language agent for an autonomous mobile robot (AMR). An operator types a request such as *"run the inspection patrol"*, *"go to the cardboard box"* or *"follow me"*; the agent plans the steps, calls robot skills, and reports the result.

Built on the [NOOA](https://pypi.org/project/nooa/) agent framework, running on an Advantech MIC-732 (Jetson AGX Orin) with NVIDIA Isaac Perceptor 3.2 and Nav2.

**Design principle: the model decides, the code verifies.** The language model can only choose actions from the skill catalog. Targets, arguments and safety conditions are checked by deterministic code; the model cannot invent coordinates, bypass checks, or drive the motors directly.

[Demo](#demo) · [Features](#features) · [Quick start](#quick-start) · [Architecture](#architecture) · [Skills](#skills) · [Requirements](#requirements) · [Tests](#tests) · [Project layout](#project-layout)

## Demo

### Click-to-goal on the live map

The operator expands the minimap, clicks a destination and confirms it. The robot drives there while the chase-cam minimap follows it. A map click skips the language model but passes the same checks as a typed request, such as map bounds and localization health, and the stop button works the same way.

![Click-to-goal demo](docs/media/demo_minimap.gif)

*Sped up 8×.* [Full video](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-15/demo_minimap.mp4) (5:09)

### Inspection patrol with three cameras

One request, *"run the inspection patrol"* (typed in Chinese), starts a fixed route. At each stop the robot takes a photo with every camera, and a vision-language model describes the photos and compares them with the previous visit. The run ends with a written report in the chat. In this recording the robot reached 4 of 7 stops. Nav2 could not reach the other three, so the patrol skipped them, carried on and listed them in the report.

![Three-camera inspection patrol demo](docs/media/demo_patrol.webp)

*Drive sped up 8×, then the final report.* [Full video](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-15/demo_patrol_3cam.mp4) (2:20, starts partway through the route)

### More videos

- [Multi-step navigation: to room 205 and back](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-11/demo_2f.mp4) (1:42)
- [Object detection and ranging](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-11/demo_yolo.mp4) (0:10)
- [All recordings](https://github.com/JORDAN0615/nooa-amr-agent/releases)

## Features

| Capability | Description |
|---|---|
| Web console | Chat, live view from three cameras, chase-cam minimap, full-map click-to-goal, E-STOP, and a shared request queue for several operators |
| Navigation | Drives to a named place, to map coordinates or to a clicked map point. Before leaving, checks that the robot's footprint fits at the goal and that Nav2 can plan a path |
| Object search | Open-vocabulary detection with Grounding DINO and stereo depth on all three cameras; a vision-language model reviews the candidate boxes. Reports where the object is, or drives up to it |
| Object memory | Objects found during patrols are stored with map coordinates. The robot can return to a known object once the operator confirms, and marks it missing if it is gone |
| Person following | On-robot YOLO26s with BoT-SORT tracking; follows the chosen person and stops when the person is lost |
| Patrol and memory | Drives a fixed route, photographs each stop and describes each photo with a VLM, compared with the previous visit. Questions can be asked by time, place or patrol run |
| Scheduling | Cron schedules created in conversation, e.g. "patrol every 3 hours". Runs that cannot start (busy, E-STOP, offline) are skipped and logged |
| Localization recovery | Relocalizes with cuVGL and applies the pose only if four consistency checks pass; otherwise stops and hands over to a person. A read-only check compares the pose with the map walls |

## Quick start

1. Set the address of your robot (`rosbridge_url`) in `robot/perceptor.yaml`, and the model server (`api_base`, `model_name`) in `.nooa/llm_config.yaml`.
2. If the model server needs an API key, export it as `DEEPSEEK_KEY`. Do not write the key into a tracked file.
3. Install and start:

```bash
uv sync

# Web console at http://127.0.0.1:8765; --dry-run plans and checks without moving the robot
uv run python -m frontend.server --dry-run

# Command line
uv run python -m robot.agent                                   # interactive mode
uv run python -m robot.agent "go to the cardboard box and come back home"   # single request
uv run python -m robot.agent --dry-run "go to the rear aisle"  # plan only, no motion
uv run python -m robot.agent --voice                           # voice input
```

The robot must be running rosbridge. Person following also needs yolo_ros and person_follower on the robot (see [`car/nooa_follow/README.md`](car/nooa_follow/README.md)). Places, map bounds, ROS topics and thresholds are configured in `robot/perceptor.yaml`.

> ⚠️ The web console has no authentication. With `--host 0.0.0.0`, anyone who can reach it on the network can drive the robot.

## Architecture

![System architecture](docs/img/agent_architecture.png)

NOOA separates deciding from doing. A language model plans one step at a time, but it can only name a tool from a fixed catalog. Everything that touches the robot is deterministic, testable code.

| Layer | Responsibility | Key modules |
|---|---|---|
| Operator interfaces | Web console, command line and voice, scheduler. All of them submit requests to the same agent | `frontend/server.py`, `frontend/static/`, `robot/scheduler.py`, `robot/voice.py` |
| System 2: planning | Chooses the next tool and its arguments from the request, the behavior rules, recent turns, the robot state, the last result and camera images | `robot/agent.py`, `robot/AGENT.md` |
| Harness: control | Validates every call against the tool schema, enforces the motion lock, limits steps, retries and recoveries, can stop at any moment, and logs every request as JSONL | `robot/agent.py`, `robot/skills/__init__.py` |
| Skills | 8 skills with 24 tools. Each tool declares whether it moves the robot and whether it works without the robot | `robot/skills/` |
| System 1: execution | Robot interface, object navigation, localization recovery and the memory store | `robot/ros2_backend.py`, `robot/object_nav.py`, `robot/parking.py`, `robot/recovery_agent.py`, `robot/wall_match.py`, `robot/memory.py` |
| System 0: robot | Isaac Perceptor, Nav2, three ZED X cameras, the detector service, the person follower and the video bridge | On the robot; `car/nooa_follow/`, `detector/` |

### Request lifecycle

1. A request arrives from the web console, the command line or a schedule. The web console queues requests from several operators (at most 5 waiting, 2 per operator). A scheduled request runs only when the robot is idle; otherwise it is skipped and the reason is recorded.
2. The planner returns exactly one action: a tool call, a question for the operator, or finish.
3. The harness checks the action. A rejected action goes back to the planner with the reason; after two rejections in a row the request stops.
4. The tool runs. Every tool runs alongside the stop signal, and stopping cancels the active Nav2 goal.
5. The result and any photos feed the next planning step, up to 8 steps per request.

A map click in the web console skips step 2: the console builds the `go_to_pose` call itself and hands it to the harness at step 3.

### Safety model

- The model never sends motor commands. It can only call tools, and each tool checks its own arguments: map bounds, known place names, and room for the robot at the goal.
- The robot refuses to move while localization is unhealthy, while E-STOP is engaged, or after the operator says not to move.
- Every request can be stopped at any moment from the console or the command line.
- The web console's E-STOP is a software stop sent over the network. It does not replace the robot's hardware emergency stop.

## Skills

Tools marked ✓ under **Moves** drive the robot and are always blocked when the operator says not to move. Tools marked ✓ under **Offline** also work when the robot is not connected.

| Skill | Tool | Moves | Offline | Purpose |
|---|---|:---:|:---:|---|
| navigation | `go_to_place` | ✓ | | Drive to a named place |
| | `go_to_pose` | ✓ | | Drive to map coordinates with a heading (also used by map click) |
| | `turn` | ✓ | | Turn in place |
| objects | `look_for` | | | Find an object with all three cameras and report where it is |
| | `go_to_object` | ✓ | | Find an object and stop 0.6 m in front of it, facing it |
| | `offer_known_object` | | | Check a remembered object's record and prepare the question for the operator |
| | `go_to_known_object` | ✓ | | Drive to where a remembered object was seen, then look for it |
| vision | `look` | | | Take photos with the cameras for the planning model to inspect |
| localization | `where_am_i` | | | Report the current pose and localization health |
| | `check_localization_alignment` | | | Read-only check of the pose against the map walls |
| | `relocalize` | ✓ | | Run the localization recovery agent |
| people | `list_people` | | | List the people the cameras currently see |
| | `find_person` | | | Pick the person matching a description |
| | `follow_person` | ✓ | | Follow a person |
| memory | `remember_here` | | | Photograph and describe the current view, compared with the last visit |
| | `recall` | | ✓ | Query stored records by time and place |
| | `list_patrol_runs` | | ✓ | List past patrol runs with their status and anomalies |
| | `recall_patrol` | | ✓ | Read or compare specific patrol runs |
| patrol | `patrol` | ✓ | | Run an inspection route |
| schedule | `schedule_task` | | ✓ | Create or replace a schedule |
| | `list_schedules` | | ✓ | List schedules and their last results |
| | `pause_schedule`, `resume_schedule`, `delete_schedule` | | ✓ | Manage a schedule |

Besides these tools, the planner can ask the operator a question (`ask_operator`) or end the request (`finish`). To add a tool, add an `@tool` method to a skill class; its description for the model is generated from the signature and docstring (see `robot/skills/base.py`).

## Requirements

| Component | Specification |
|---|---|
| Robot | Advantech MIC-732 (Jetson AGX Orin 64GB, JetPack 6.2) |
| Localization and navigation | Isaac Perceptor 3.2 (`--wheel-odom` mode), Nav2 (MPPI) |
| Cameras | 3 × Stereolabs ZED X, front and two sides (1920×1200, NEURAL_LIGHT depth) |
| Planning model | Any OpenAI-compatible API with image input, configured in `.nooa/llm_config.yaml` |
| Object detection | Grounding DINO tiny (`detector/`, runs in a container on the robot) |
| Person detection | yolo_ros + YOLO26s TensorRT (`car/nooa_follow/`) |
| Connectivity | The control host connects to the robot through rosbridge (WebSocket) |
| Control host | Python 3.12, [uv](https://docs.astral.sh/uv/) |

## Tests

Tests run against a simulated Perceptor (`robot/fake_rosbridge.py`); no robot is needed:

```bash
uv run python -m robot.test.test_agent            # agent and harness
uv run python -m robot.test.test_skills           # skill and tool definitions
uv run python -m robot.test.test_object_nav       # object search and parking spots
uv run python -m robot.test.test_follow           # person following
uv run python -m robot.test.test_recovery_agent   # localization recovery
uv run python -m robot.test.eval_agent_rules      # tool choice with the real model (needs the model server)
```

All tests live in `robot/test/`.

## Project layout

```
robot/            agent, skills, robot interface, localization recovery, tests
  agent.py          operator agent and harness (main entry point)
  skills/           navigation, objects, vision, localization, people, memory, patrol, schedule
  perceptor.yaml    places, patrol routes, ROS topics, thresholds
frontend/         web console (aiohttp + WebSocket, no build step)
car/nooa_follow/  on-robot person-follow node, Nav2 behavior tree, deploy scripts
detector/         Grounding DINO detection service
maps/             maps and place reference images
docs/             architecture diagram, demo media, mapping notes
```

## Further reading (in Chinese)

- [`frontend/README.md`](frontend/README.md): web console guide
- [`car/nooa_follow/README.md`](car/nooa_follow/README.md): deploying and rolling back the follow node
- [`robot/AGENT.md`](robot/AGENT.md): the agent's behavior rules
