import type { ExampleQuestion, RetrievalResult } from '../types/stair';

export const EXAMPLE_QUESTIONS: ExampleQuestion[] = [
  {
    id: 'ex-derivatives',
    question: 'How is the derivative of a scalar function formally defined in deep learning optimization?',
    topic: 'Calculus & Optimization',
    expectedAlias: 'Bi',
    expectedSection: 'Derivatives and Differentiation',
  },
  {
    id: 'ex-application',
    question: 'How does Bayes theorem update disease probability after two positive diagnostic tests?',
    topic: 'Probability & Inference',
    expectedAlias: 'CI',
    expectedSection: 'Application',
  },
  {
    id: 'ex-objective',
    question: 'Why are objective functions often referred to as loss functions in machine learning?',
    topic: 'Key Components',
    expectedAlias: 'AJ',
    expectedSection: 'Objective Functions',
  },
  {
    id: 'ex-softmax',
    question: 'Why cannot raw linear layer logits directly represent class probabilities without softmax?',
    topic: 'Classification',
    expectedAlias: 'DA',
    expectedSection: 'Softmax Operation',
  },
  {
    id: 'ex-attention',
    question: 'Why does scaled dot-product attention divide the query-key dot product by the square root of d?',
    topic: 'Transformers',
    expectedAlias: 'MI',
    expectedSection: 'Scaled Dot-Product Attention',
  },
  {
    id: 'ex-fallback',
    question: 'Explain why affine transformations require an explicit bias vector even for zero-valued inputs.',
    topic: 'Fallback Demo Case',
    expectedAlias: 'CM',
    expectedSection: 'Linear Model',
  },
];

interface DemoSectionMatch {
  keywords: string[];
  result: Omit<RetrievalResult, 'question' | 'latencyMs' | 'mode' | 'resolutionStatus'>;
}

const DEMO_CORPUS_MATCHES: DemoSectionMatch[] = [
  {
    keywords: ['derivative', 'differentiation', 'calculus', 'instantaneous', 'rate of change', 'limit', 'scalar function'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Derivatives and Differentiation',
      sectionId: 'sec_0042_derivatives_and_differentiation',
      sectionAlias: 'Bi',
      chapter: 'Preliminaries',
      hierarchyPath: ['Preliminaries', 'Calculus', 'Derivatives and Differentiation'],
      pdfPage: 'pp. 85–88',
      retrievedContent:
        "2.4.1 Derivatives and Differentiation — In deep learning, we typically choose loss functions that are differentiable with respect to our model's parameters. For a scalar function f : R -> R, the derivative is defined as f'(x) = lim_{h->0} (f(x + h) - f(x)) / h (Eq. 2.4.1), representing the instantaneous rate of change of f(x) with respect to x.",
      predictionStatus: 'Valid Leaf Prediction (Demo)',
      fallbackUsed: false,
      matchScoreLabel: 'Demo Alias Hit (Bi)',
    },
  },
  {
    keywords: ['bayes', 'hiv', 'diagnostic', 'disease', 'posterior', 'two positive', 'test'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Application',
      sectionId: 'sec_0057_application',
      sectionAlias: 'CI',
      chapter: 'Preliminaries',
      hierarchyPath: ['Preliminaries', 'Probability', 'Application'],
      pdfPage: 'pp. 100–101',
      retrievedContent:
        'Application (Section 2.6.3) — Given prior P(H=1) = 0.0015 and diagnostic test D1 (1% false positive rate, 100% sensitivity), marginalizing yields P(D1=1) = 0.011485 and P(H=1 | D1=1) = 0.1306 (13.06%). Adding a second conditionally independent positive test D2 raises the posterior probability to P(H=1 | D1=1, D2=1) = 0.8307.',
      predictionStatus: 'Valid Leaf Prediction (Demo)',
      fallbackUsed: false,
      matchScoreLabel: 'Demo Alias Hit (CI)',
    },
  },
  {
    keywords: ['objective', 'loss function', 'squared error', 'lower is better', 'surrogate'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Objective Functions',
      sectionId: 'sec_0007_objective_functions',
      sectionAlias: 'AJ',
      chapter: 'Introduction',
      hierarchyPath: ['Introduction', 'Key Components', 'Objective Functions'],
      pdfPage: 'p. 39',
      retrievedContent:
        '1.2.3 Objective Functions — Formal measures of how good or bad our models are. By convention, objective functions are formulated so that lower is better (converting maximization problems by flipping the sign), which is why they are commonly called loss functions—such as squared error for numerical prediction.',
      predictionStatus: 'Valid Leaf Prediction (Demo)',
      fallbackUsed: false,
      matchScoreLabel: 'Demo Alias Hit (AJ)',
    },
  },
  {
    keywords: ['softmax', 'logit', 'probabilities', 'category', 'sum to 1'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Softmax Operation',
      sectionId: 'sec_0087_softmax_operation',
      sectionAlias: 'DA',
      chapter: 'Linear Neural Networks',
      hierarchyPath: ['Linear Neural Networks', 'Softmax Regression', 'Softmax Operation'],
      pdfPage: 'p. 129',
      retrievedContent:
        '3.4.4 Softmax Operation — Raw linear layer logits o cannot directly serve as class probabilities because nothing constrains them to be non-negative or sum to 1. Softmax exponentiates logits and normalizes across classes so predicted outputs y_hat_j form a valid discrete probability distribution.',
      predictionStatus: 'Valid Leaf Prediction (Demo)',
      fallbackUsed: false,
      matchScoreLabel: 'Demo Alias Hit (DA)',
    },
  },
  {
    keywords: ['scaled dot-product', 'attention', 'square root', 'query', 'key', 'variance'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Scaled Dot-Product Attention',
      sectionId: 'sec_0340_scaled_dot_product_attention',
      sectionAlias: 'MI',
      chapter: 'Attention Mechanisms',
      hierarchyPath: ['Attention Mechanisms', 'Attention Scoring Functions', 'Scaled Dot-Product Attention'],
      pdfPage: 'pp. 427–428',
      retrievedContent:
        '10.3.3 Scaled Dot-Product Attention — When query and key elements are independent zero-mean unit-variance random variables of length d, their dot product has variance d. Dividing by sqrt(d) in a(q, k) = q^T k / sqrt(d) (Eq. 10.3.4) keeps dot-product variance at 1 regardless of vector dimension d.',
      predictionStatus: 'Valid Leaf Prediction (Demo)',
      fallbackUsed: false,
      matchScoreLabel: 'Demo Alias Hit (MI)',
    },
  },
  {
    keywords: ['affine', 'bias', 'linear model', 'weighted sum', 'zero-valued', 'price'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Linear Model',
      sectionId: 'sec_0061_linear_model',
      sectionAlias: 'CM',
      chapter: 'Linear Neural Networks',
      hierarchyPath: ['Linear Neural Networks', 'Linear Regression', 'Linear Model'],
      pdfPage: 'p. 108',
      retrievedContent:
        '3.1.1 Linear Model — Expresses target prediction as an affine transformation y_hat = w1*x1 + ... + wd*xd + b (Eq. 3.1.2). Even when all input features could never be zero in practice, the bias term b is required to avoid restricting the expressivity of the model.',
      predictionStatus: 'Fallback Resolution (Demo)',
      fallbackUsed: true,
      matchScoreLabel: 'Demo Structural Fallback (49.55% rate in eval)',
    },
  },
  {
    keywords: ['model', 'smiley', 'sensor', 'deep learning', 'successive transformations'],
    result: {
      isDemo: true,
      demoNotice: 'Demonstration Mode: Simulated STAIR V3 response from curated demonstration data. Live Qwen2.5-0.5B + LoRA model is not connected.',
      predictedSection: 'Models',
      sectionId: 'sec_0006_models',
      sectionAlias: 'AG',
      chapter: 'Introduction',
      hierarchyPath: ['Introduction', 'Key Components', 'Models'],
      pdfPage: 'p. 39',
      retrievedContent:
        '1.2.2 Models — Computational machinery for ingesting data of one type and producing predictions of a possibly different type. Deep learning focuses on statistical models composed of many successive transformations chained from top to bottom.',
      predictionStatus: 'Valid Leaf Prediction (Demo)',
      fallbackUsed: false,
      matchScoreLabel: 'Demo Alias Hit (AG)',
    },
  },
];

export function simulateDemoRetrieval(question: string): RetrievalResult {
  const normalized = question.trim().toLowerCase();
  let bestMatch: DemoSectionMatch | null = null;
  let bestHits = 0;

  for (const candidate of DEMO_CORPUS_MATCHES) {
    const hits = candidate.keywords.reduce(
      (acc, kw) => (normalized.includes(kw) ? acc + 1 : acc),
      0
    );
    if (hits > bestHits) {
      bestHits = hits;
      bestMatch = candidate;
    }
  }

  if (bestMatch && bestHits > 0) {
    return {
      ...bestMatch.result,
      mode: 'demo',
      resolutionStatus: 'resolved',
      question,
      latencyMs: 1840,
    };
  }

  return {
    isDemo: true,
    mode: 'demo',
    resolutionStatus: 'resolved',
    demoNotice:
      'DEMONSTRATION MODE: No exact demo-preset keyword matched; showing simulated STAIR fallback resolution from sample textbook registry.',
    question,
    predictedSection: 'Models',
    sectionId: 'sec_0006_models',
    sectionAlias: 'AG',
    chapter: 'Introduction',
    hierarchyPath: ['Introduction', 'Key Components', 'Models'],
    pdfPage: 'p. 39',
    retrievedContent:
      '1.2.2 Models — In demonstration mode, unrecognized queries resolve via simulated lexical fallback (mirroring STAIR V3 behavior when raw alias generation triggers fallback resolution). Connect the FastAPI + Colab backend for live inference.',
    predictionStatus: 'Fallback Resolution (Demo)',
    fallbackUsed: true,
    latencyMs: 1937,
    matchScoreLabel: 'Demo Fallback Simulation',
  };
}
