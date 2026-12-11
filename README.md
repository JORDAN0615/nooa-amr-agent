# NOOA AMR Agent

A natural-language agent for an autonomous mobile robot (AMR). An operator types a request such as *"run the inspection patrol"*, *"go to the cardboard box"* or *"follow me"*; the agent plans the steps, calls robot skills, and reports the result.

Built on the [NOOA](https://pypi.org/project/nooa/) agent framework, running on an Advantech MIC-732 (Jetson AGX Orin) with NVIDIA Isaac Perceptor 3.2 and Nav2.

**Design principle: the model decides, the code verifies.** The language model can only choose actions from the skill catalog. Targets, arguments and safety conditions are checked by deterministic code; the model cannot invent coordinates, bypass checks, or drive the motors directly.

## Demo

Inspection patrol: the operator asks for the inspection patrol, the agent calls the `patrol` skill, drives to each stop, photographs four directions at every stop and stores them in memory, then returns home on its own.

![Inspection patrol demo](docs/media/demo_patrol.gif)

Full videos: [Inspection patrol](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-11/demo_patrol.mp4) (3:24) · [Multi-step navigation: to room 205 and back](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-11/demo_2f.mp4) (1:42) · [Object detection and ranging](https://github.com/JORDAN0615/nooa-amr-agent/releases/download/media-2026-12-11/demo_yolo.mp4) (0:10) · [All demo videos](https://github.com/JORDAN0615/nooa-amr-agent/releases/tag/media-2026-12-11)

## Features

| Capability | Description |
|---|---|
| Navigation | Drive to a named place or to map coordinates. Before leaving, checks that the robot footprint fits at the goal and that Nav2 can plan a path |
| Object search | Open-vocabulary detection with Grounding DINO plus ZED X depth; report where an object is, or drive up to it |
| Person following | On-robot YOLOv8 with BoT-SORT tracking; follows the chosen person and stops when the person is lost |
| Patrol and memory | Drive a fixed route, photograph each stop, store VLM descriptions, and answer questions by time and place |
| Scheduling | Create cron schedules in conversation, e.g. "patrol every 3 hours" |
| Localization recovery | When localization fails, a recovery agent relocalizes with cuVGL and applies the pose only if four consistency checks pass; otherwise it stops and hands over to a person |

## Architecture

![System architecture](docs/img/agent_architecture.png)

| Layer | Responsibility | Code |
|---|---|---|
| **System 2**: plan | Chooses the next action from the skill catalog, given the request, the robot state and the last result | `robot/agent.py`, `robot/skills/`, `robot/AGENT.md` |
| **Harness**: control | Argument validation, blocking motion when told "don't move", retry and step limits, run logs, interrupt at any time | `robot/agent.py` |
| **System 1**: execute | Skill implementations and safety checks: localization health, map bounds, parking space, timeouts | `robot/ros2_backend.py`, `robot/object_nav.py`, `robot/parking.py` |
| **System 0**: robot | Isaac Perceptor (cuVSLAM, cuVGL, nvblox), Nav2, ZED X, YOLO follow node | On the robot (`car/nooa_follow/`) |

### Skills

Tools marked ✓ move the robot and are always blocked when the operator says not to move.

| Skill | Tools | Moves | Purpose |
|---|---|:---:|---|
| navigation | `go_to_place`, `go_to_pose`, `turn` | ✓ | Drive to a named place or coordinates, or turn in place |
| objects | `look_for` | | Find an object and report its position and distance |
| | `go_to_object` | ✓ | Stop 0.6 m in front of an object, facing it |
| vision | `look` | | Take a front-camera photo for the planning model to inspect |
| localization | `where_am_i` | | Report the current pose and localization health |
| | `relocalize` | ✓ | Run the localization recovery agent |
| people | `list_people`, `find_person` | | List detected people, or pick the person matching a description |
| | `follow_person` | ✓ | Follow a person |
| memory | `remember_here`, `recall` | | Record the current view; query past records |
| patrol | `patrol` | ✓ | Run an inspection route |
| schedule | `schedule_task`, `list_schedules`, … | | Create and manage schedules |

To add a tool, add an `@tool` method to the skill class; its description for the model is generated automatically (see `robot/skills/base.py`).

## Requirements

| Component | Specification |
|---|---|
| Robot | Advantech MIC-732 (Jetson AGX Orin 64GB, JetPack 6.2) |
| Localization and navigation | Isaac Perceptor 3.2 (`--wheel-odom` mode), Nav2 (MPPI) |
| Camera | Stereolabs ZED X (1920×1200, NEURAL_LIGHT depth) |
| Planning model | Any OpenAI-compatible API with image input, configured in `.nooa/llm_config.yaml` |
| Object detection | Grounding DINO tiny (`detector/`, runs in a container on the robot) |
| Person detection | yolo_ros + YOLOv8n TensorRT (`car/nooa_follow/`) |
| Connectivity | The control host connects to the robot through rosbridge (WebSocket) |
| Control host | Python 3.12, [uv](https://docs.astral.sh/uv/) |

## Quick start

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
docs/             architecture diagram, demo videos, handoff notes
```

## Further reading (in Chinese)

- [`docs/HANDOFF_nooa_agent.md`](docs/HANDOFF_nooa_agent.md): field-test log and known issues
- [`frontend/README.md`](frontend/README.md): web console guide
- [`car/nooa_follow/README.md`](car/nooa_follow/README.md): deploying and rolling back the follow node
- [`robot/AGENT.md`](robot/AGENT.md): the agent's behavior rules
