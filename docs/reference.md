# Sources and acknowledgments

The six adapted methods are Reflexion, Mem0, FinMem, AgeMem, MemHarness and Experience-Following. See the experimental details in the paper for their respective storage and management operations. The adaptations share the same portfolio interface and deterministic lexical retrieval. Full-mechanism comparisons are identified separately.

| Component | Use |
| --- | --- |
| [PortBench](https://github.com/AgenticFinLab/portbench) | Market provider, snapshots and portfolio environment |
| [Reflexion](https://github.com/noahshinn/reflexion) | Historical evaluation, reflection and retry design adapted to financial episodes |
| [Mem0](https://github.com/mem0ai/mem0/tree/v0.1.93) | Native fact extraction, vector retrieval and update operations |
| [FinMem](https://github.com/pipiku915/FinMem-LLM-StockTrading/tree/be814aa47970de9bf2fdd6a1d5a60ae5cf361b46) | Layered memory and working reflection in the extension |
| [AgeMem](https://github.com/y1y5/AgeMem) | Context management and durable memory operations |
| [French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | FF49 daily value-weighted returns |

Install upstream implementations separately under their respective terms. The repository includes the research adapters and derived measurements. The author-created overview is provided for the paper. The GLM mark in the illustrative case identifies the model and remains the property of its owner. Fonts used by the original drawings are not bundled. Market data and third-party marks are outside the code license.
