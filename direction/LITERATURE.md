# Closest published work

Closest paper: Sun et al. 2024, arXiv id: 2406.19228 (Tools Fail): prompted LLMs solving arithmetic with a broken calculator often accept its wrong outputs; accuracy drops well below their no-tool accuracy, and detection improves when framed as accept/reject.

Gap this starter takes: Sun et al. and Jegatheesan et al. 2026 (arXiv 2610.08097, one corrupted tool result per math trial) evaluate prompted models; nobody trains a model with RL against a tool of known error rate and maps where the learned call policy switches and whether checking emerges. Also close: Zhou et al. 2026 (arXiv 2606.06976, TRUST: uncertainty-aligned RL reward for when to call tools), Feng et al. 2025 (arXiv 2504.11536, ReTool: RL for tool use), arXiv 2604.08281 (adaptive tool trust calibration for math reasoning), arXiv 2605.27209 (training agents under injected tool noise).

Verdict: PARTLY KNOWN. Overtrust in faulty tools is known; the RL switch rule and the absence of learned checking under outcome reward are not measured.
