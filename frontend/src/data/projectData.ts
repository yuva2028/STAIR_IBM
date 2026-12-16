import type { ProjectInfoData, ProjectStatsPayload } from '../types/stair';

export const PROJECT_STATS_DATA: ProjectStatsPayload = {
  isDemo: false,
  stats: [
    {
      id: 'toc-nodes',
      label: 'ToC Hierarchy Nodes',
      value: '1,037',
      numericValue: 1037,
      sublabel: 'Native PDF bookmarks across 24 chapters',
      accent: 'purple',
    },
    {
      id: 'leaf-sections',
      label: 'Leaf Sections',
      value: '777',
      numericValue: 777,
      sublabel: '2-character alias-indexed target nodes',
      accent: 'blue',
    },
    {
      id: 'dataset-samples',
      label: 'V4 Dataset Samples',
      value: '2,261',
      numericValue: 2261,
      sublabel: '1,518 train · 247 validation · 496 test',
      accent: 'cyan',
    },
    {
      id: 'test-samples',
      label: 'V4 Test Samples',
      value: '496',
      numericValue: 496,
      sublabel: '100% valid leaf adherence · 263/496 Recall@1',
      accent: 'emerald',
    },
    {
      id: 'training-steps',
      label: 'V4 Recall@1 (vs 2.7% V3)',
      value: '53.02%',
      numericValue: 53,
      sublabel: '3 epochs on Colab T4 · 0.537s mean latency',
      accent: 'amber',
    },
  ],
  modelInfo: {
    model: 'Qwen2.5-0.5B-Instruct',
    fineTuning: 'LoRA (V4)',
    rank: 16,
    alpha: 32,
    trainingStatus: 'Completed',
    epochs: 3,
    learningRate: '2e-4',
    maxSeqLength: 3072,
    targetFormat: 'Top-20 Shortlist → Alias: <2-char>',
    checkpointPath: 'STAIR_Artifacts_V4/adapters/stair-v4-final',
  },
  architecturePipeline: [
    {
      id: 'd2l-pdf',
      step: 1,
      label: 'D2L PDF',
      shortTag: 'Input Corpus',
      description:
        'Source textbook "Dive into Deep Learning" (1,017 pages) ingested as raw academic PDF with native hierarchical outline bookmarks.',
      artifact: 'data/raw/dive_into_deep_learning.pdf',
      metricBadge: '1,017 pages',
    },
    {
      id: 'pdf-extraction',
      step: 2,
      label: 'Boundary Cleanup',
      shortTag: '0 Dup Reconstructor',
      description:
        'Boundary-aware sibling removal trimmed 650/777 sections, removing 628,914 leaked chars and eliminating duplicate groups 105 → 0.',
      artifact: 'data/processed/sections_reconstructed_v4.json',
      metricBadge: '105 → 0 dups',
    },
    {
      id: 'toc-processing',
      step: 3,
      label: 'ToC Processing',
      shortTag: 'Outline Tree',
      description:
        'Builds multi-level hierarchical Table of Contents tree linking 24 chapters, sections, and subsections with start/end page spans.',
      artifact: 'data/processed/toc.json',
      metricBadge: '1,037 nodes',
    },
    {
      id: 'section-registry',
      step: 4,
      label: 'Section Registry',
      shortTag: 'Leaf Index',
      description:
        'Flattens terminal nodes into 777 unique leaf sections and assigns compact 2-character collision-free aliases (AA–ZZ).',
      artifact: 'data/datasets/section_registry.json',
      metricBadge: '777 leaves',
    },
    {
      id: 'dataset',
      step: 5,
      label: 'V4 Dataset',
      shortTag: 'Q&A Splits',
      description:
        '2,261 clean grounded Q&A pairs across 775 sections partitioned into train (1,518), validation (247), and held-out test (496).',
      artifact: 'data/datasets/v4/stair_v4_train.json',
      metricBadge: '2,261 samples',
    },
    {
      id: 'qwen-lora',
      step: 6,
      label: 'BM25 + Qwen LoRA',
      shortTag: 'Top-20 Shortlist',
      description:
        'BM25Okapi shortlists Top-20 candidates (93.35% recall); Qwen2.5-0.5B-Instruct LoRA (r=16, alpha=32, 3 epochs) reranks via alias prediction.',
      artifact: 'STAIR_Artifacts_V4/adapters/stair-v4-final',
      metricBadge: '3 epochs · FP16',
    },
    {
      id: 'alias-prediction',
      step: 7,
      label: 'Alias Prediction',
      shortTag: 'Structure Head',
      description:
        'Generates compact 2-character section alias from candidate shortlist. V4 achieved 100.00% valid leaf adherence across all 496 test queries.',
      artifact: 'Target Section Alias: <alias>',
      metricBadge: '100% valid',
    },
    {
      id: 'section-resolution',
      step: 8,
      label: 'Section Resolution',
      shortTag: 'Grounding',
      description:
        'Maps predicted alias via section_alias_map.json to section metadata, PDF page citation, and clean text in 0.537s mean latency.',
      artifact: 'colab/stair_v4_inference_server.py',
      metricBadge: '0.537s mean',
    },
  ],
  datasetSplits: [
    { split: 'V5 Train', count: 1436, share: '49.3%', color: '#8B5CF6' },
    { split: 'V5 Validation', count: 738, share: '25.3%', color: '#3B82F6' },
    { split: 'V5 Test', count: 738, share: '25.3%', color: '#22D3EE' },
  ],
  recentActivity: [
    {
      id: 'act-1',
      title: 'V5 Hybrid RRF vs. Flat Dense RAG Verified (738 Questions)',
      detail:
        'BM25 + all-MiniLM-L6-v2 RRF achieved 69.11% Section Top-1, 97.70% Top-20, and 70.87% Page Hit@1 vs. 20.46% for Flat 512w Dense RAG.',
      timestamp: 'V5 Benchmark',
      status: 'completed',
      targetPage: 'evaluation',
    },
    {
      id: 'act-2',
      title: 'Batch Reconstruction Eliminated Duplicate Groups 105 → 0',
      detail:
        'Trimmed 650/777 sections in sections_reconstructed_v4.json, removing 628,914 chars of leaked sibling text.',
      timestamp: 'Data Quality Lab',
      status: 'validated',
      targetPage: 'data-quality',
    },
    {
      id: 'act-3',
      title: 'STAIR V4 LoRA Training & 496-Sample Colab Eval Completed',
      detail:
        'Trained 3 epochs on Colab T4: Recall@1 jumped from 2.7% (V3) to 53.02% (263/496), valid leaf rate reached 100.00%, latency dropped to 0.537s.',
      timestamp: 'V4 Colab Eval',
      status: 'completed',
      targetPage: 'evaluation',
    },
    {
      id: 'act-4',
      title: 'Multi-PDF Upload & Balanced V5 Training Bundle Ready',
      detail:
        'Added drag-and-drop PDF extraction plus balanced 2,912-sample V5 training bundle (STAIR_training_bundle_v5.zip).',
      timestamp: 'Full-Stack V5',
      status: 'completed',
      targetPage: 'explorer',
    },
  ],
  completionMilestones: [
    {
      id: 'ms-1',
      label: 'PDF Extraction & 1,037-Node ToC Tree',
      detail: '1,017 pages parsed into 1,037 ToC nodes and 777 leaf sections',
      status: 'completed',
      percent: 100,
    },
    {
      id: 'ms-2',
      label: 'Zero-Duplicate Boundary Reconstruction',
      detail: '650/777 sections trimmed, 628,914 chars removed, duplicate groups eliminated 105 → 0',
      status: 'completed',
      percent: 100,
    },
    {
      id: 'ms-3',
      label: 'V4 Colab LoRA & Balanced V5 Dataset',
      detail: 'V4 hit 53.02% Recall@1 (100% valid leaf); balanced 2,912-sample V5 dataset ready',
      status: 'completed',
      percent: 100,
    },
    {
      id: 'ms-4',
      label: 'V5 Hybrid RRF vs. Flat Dense RAG Eval',
      detail: '70.87% Page Hit@1 (97.70% Top-20) vs 20.46% Flat 512w Dense RAG over 738 questions',
      status: 'completed',
      percent: 100,
    },
    {
      id: 'ms-5',
      label: 'Full-Stack Dashboard, PDF Upload & Citations',
      detail: 'React + FastAPI backend, drag-and-drop PDF extraction, ⌘K palette, cited grounding',
      status: 'completed',
      percent: 100,
    },
    {
      id: 'ms-6',
      label: 'Colab GPU Run for Rank-Aware V5 LoRA',
      detail: 'Run stair_qwen_lora_colab_v5.ipynb on Colab T4 GPU to measure live V5 LoRA Recall@1',
      status: 'in_progress',
      percent: 90,
    },
  ],
};

export const PROJECT_INFO_DATA: ProjectInfoData = {
  project: 'STAIR V5',
  fullName: 'STAIR V5 — Structure-Aware Intelligent Retrieval System',
  book: 'Dive into Deep Learning',
  bookAuthors: 'Aston Zhang, Zachary C. Lipton, Mu Li, and Alexander J. Smola',
  baseModel: 'Qwen2.5-0.5B-Instruct',
  fineTuning: 'LoRA + Hybrid BM25/MiniLM RRF',
  loraRank: 16,
  loraAlpha: 32,
  framework: 'PyTorch',
  environment: 'Google Colab + FastAPI + React',
  compute: 'NVIDIA T4 + CPU MiniLM',
  storage: 'Google Drive',
  objectives: [
    'Replace arbitrary fixed-size RAG chunks (20.46% Dense Page Hit@1) with structure-aware retrieval anchored to textbook Table of Contents leaf sections (70.87% Page Hit@1).',
    'Eliminate multi-section PDF page collisions via boundary-aware sibling trimming (cutting duplicate groups 105 → 0 across 777 leaf sections).',
    'Pair Hybrid BM25 + all-MiniLM-L6-v2 RRF shortlisting (97.70% Top-20 recall) with LoRA fine-tuned Qwen2.5-0.5B-Instruct for compact 2-char alias resolution.',
    'Support dynamic custom PDF textbook uploads, grounded page-cited answers, and side-by-side RAG comparison in an interactive web dashboard.',
  ],
  limitations: [
    'On the V4 Colab run (496 queries), pure BM25 Top-1 (63.10%) outperformed the V4 0.5B LoRA checkpoint (53.02%) due to rank-unaware prompting and train/test title leakage.',
    'V5 rank-aware training bundle (2,912 balanced samples) is packaged and locally validated, awaiting Colab T4 GPU fine-tuning execution to record live V5 LoRA accuracy.',
    'Current faithfulness scoring uses an extractive lexical grounding proxy (1.0) rather than an independent NLI/LLM-as-judge RAGAS evaluator.',
  ],
  futureWork: [
    'Execute stair_qwen_lora_colab_v5.ipynb on Colab T4 (scaling rank-aware prompting to Qwen2.5-1.5B) so LoRA reranking surpasses the 69.11% Hybrid RRF Top-1 baseline.',
    'Integrate NLI/LLM-as-judge faithfulness scoring (e.g., RAGAS / DeBERTa NLI) alongside local extractive grounding metrics.',
    'Persist uploaded custom PDF dense vector indices to disk so large textbooks skip startup re-embedding across backend restarts.',
  ],
};
