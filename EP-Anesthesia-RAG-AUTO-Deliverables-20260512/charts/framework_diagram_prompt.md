# Framework Diagram Prompt

**Paper**: EPRAF: A Proposed Hallucination-Aware Evaluation Framework for Electrophysiology Anesthesia RAG

## Image Generation Prompt

Create a clean, professional academic methodology diagram for a machine learning conference paper, rendered in flat vector-art style on a white background (#FFFFFF) with very light grey panel zones (#F5F5F7). Use a left-to-right primary flow with a vertical sub-pipeline branching downward.

Left entry node: a rounded rectangle labeled "Clinical Query Input" in muted blue (#4477AA) with a small stethoscope icon suggestion. Arrow flows right into a central column of four stacked retrieval condition modules in teal (#44AA99) with soft drop shadows: "Dense Retrieval Only," "Sparse BM25," "Hybrid Fusion," and "Hybrid + Cross-Encoder Reranking" — connected by vertical brackets labeled "Ablation Protocol (4 Conditions)."

From each retrieval module, horizontal arrows feed into a shared "Synthetic Corpus" cylinder shape in light slate (#6688BB). A downward arrow from the corpus leads to an "Evidence-Anchor Annotation" box in warm gold (#CCBB44), with a sub-label "AnchorScore Metric."

To the right of the retrieval column, a large rounded rectangle in soft purple (#AA3377 at 20% opacity fill, full-opacity border) labeled "NLI Hallucination Detection Pipeline" contains two internal sub-boxes: "Premise–Hypothesis Pairing" and "Binary + Graded Scoring," connected by a small downward arrow.

All four retrieval conditions feed via converging arrows into a bottom-wide evaluation bus bar in dark teal (#2D7A6E), labeled "EPRAF Evaluation Harness." From this bus, three output metric boxes branch rightward in rounded rectangles: "Token F1," "MAP@K," and "AnchorScore" — each in muted blue (#4477AA). A final rightmost node labeled "Benchmark Report (50-Query Taxonomy)" sits in warm accent (#CCBB44).

All arrows are 2pt weight with filled arrowheads. Font: clean sans-serif, 10–12pt labels only. No gradients, no photorealism, minimal text.

## Usage Instructions

1. Copy the prompt above into an AI image generator (DALL-E 3, Midjourney, Ideogram, etc.)
2. Generate the image at high resolution (2048x1024 or similar landscape)
3. Save as `framework_diagram.png` in the same `charts/` folder
4. Insert into the paper's Method section using:
   - LaTeX: `\includegraphics[width=\textwidth]{charts/framework_diagram.png}`
   - Markdown: `![Framework Overview](charts/framework_diagram.png)`
