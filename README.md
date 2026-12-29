# ChoreoTrace public site

The built files of a research prototype that shows where two dances follow the same moves in the same order.
Everything runs in the visitor's browser: videos are not uploaded.

- Sample dances are computer-made. The stored dances are kept as movement embeddings, without skeletons, video or links.
- Results are evidence for a closer look, not a finding that anything was copied, and not legal advice.
- Uses Pyodide, NumPy, ONNX Runtime Web and MediaPipe. `pose_landmarker_lite.task` is Google's MediaPipe pose model (Apache License 2.0).
