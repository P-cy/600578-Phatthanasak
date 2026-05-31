# Short Idea Description

The system finds the person who stays still the longest in a surveillance-style entrance video. It first detects people with YOLO and tracks them with BoT-SORT plus OSNet ReID. Because tracker IDs can switch when people overlap or walk in front of each other, an identity guard checks appearance, color, and motion to split or reconnect short ID fragments.

The final score is not based on how long a person is visible. Instead, each final `GID` is measured only during stationary intervals. A person must remain still for at least 2 seconds before that interval is counted. This avoids counting people who simply walk through the scene.

Local run output:

- Annotated video: `result.mp4` generated locally, not committed to git
- Winner: `GID 1`
- Longest stationary time: `42.73s`
- Time window: `32.66s` to `75.40s`
