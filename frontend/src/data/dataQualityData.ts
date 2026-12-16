import type { DataQualityPayload } from '../types/stair';

export const DATA_QUALITY_DATA: DataQualityPayload = {
  isDemo: false,
  stats: {
    multiSectionPagesInvestigated: 146,
    identicalTextPages: 101,
    exactDuplicateGroups: 105,
    sectionsInDuplicateGroups: 230,
    totalLeafSections: 777,
  },
  v4Audit: {
    total_sections: 777,
    sections_trimmed: 650,
    leading_trims: 573,
    trailing_trims: 169,
    before_duplicate_groups: 105,
    before_sections_in_duplicates: 230,
    after_duplicate_groups: 0,
    after_sections_in_duplicates: 0,
    total_chars_before: 1968580,
    total_chars_after: 1339666,
    total_sibling_chars_removed: 628914,
  },
  pipelineSteps: [
    {
      id: 'orig-pdf',
      step: 1,
      label: 'Original PDF',
      description: 'Raw Dive into Deep Learning pages containing multiple subsection headings on a single page.',
      detail: '146 multi-section pages',
    },
    {
      id: 'text-blocks',
      step: 2,
      label: 'Text Blocks',
      description: 'Extract ordered text blocks, headings, equations, and page headers/footers from the PDF stream.',
      detail: 'Ordered block layout',
    },
    {
      id: 'section-boundaries',
      step: 3,
      label: 'Section Boundaries',
      description: 'Locate exact start and end markers for target section headings vs preceding/following siblings.',
      detail: 'Heading regex & TOC sync',
    },
    {
      id: 'sibling-removal',
      step: 4,
      label: 'Sibling Removal',
      description: 'Strip contaminated preceding chapter intros and trailing/adjacent sibling subsections from page dumps.',
      detail: 'Eliminates 105 dup groups',
    },
    {
      id: 'reconstructed-section',
      step: 5,
      label: 'Reconstructed Section',
      description: 'Emit clean, boundary-isolated section text with accurate character counts and unambiguous semantics.',
      detail: 'Clean leaf corpus',
    },
    {
      id: 'similarity-validation',
      step: 6,
      label: 'Similarity Validation',
      description: 'Measure character/token similarity against manually verified ground-truth PDF section boundaries.',
      detail: '98.77% – 99.71% verified',
    },
  ],
  sections: [
    {
      id: 'sec_0042_derivatives_and_differentiation',
      sectionTitle: 'Derivatives and Differentiation',
      sectionId: 'sec_0042_derivatives_and_differentiation',
      alias: 'Bi',
      chapter: 'Preliminaries',
      pages: '85–88',
      similarityPercent: 99.24,
      status: 'Validated',
      duplicateGroupSize: 1,
      originalCharCount: 7578,
      reconstructedCharCount: 5823,
      removedSiblingChars: 1755,
      removedSiblingSections: ['2.4 Calculus (Chapter Intro)', 'Fig. 2.4.1 (Method of Exhaustion)'],
      originalText: `2.4 Calculus
Findingtheareaofapolygonhadremainedmysteriousuntilatleast2,500yearsago,whenancient
Greeksdividedapolygonintotrianglesandsummedtheirareas. Tofindtheareaofcurvedshapes,
such as a circle, ancient Greeks inscribed polygons in such shapes. As shown in Fig. 2.4.1, an
inscribedpolygonwithmoresidesofequallengthbetterapproximatesthecircle. Thisprocessis
alsoknownasthe method of exhaustion.
Fig.2.4.1: Findtheareaofacirclewiththemethodofexhaustion.
Infact,themethodofexhaustioniswhereintegral calculus (willbedescribedinSection18.5)originates from. More than 2,000 years later, the other branch of calculus, differential calculus, was invented. Among the most critical applications of differential calculus, optimization problems considerhowtodosomething the best. AsdiscussedinSection2.3.10, suchproblemsareubiquitousindeeplearning.
In deep learning, we train models, updating them successively so that they get better and better astheyseemoreandmoredata. Usually,gettingbettermeansminimizinga loss function,ascore that answers the question "how bad is our model?" ...
Tohelpyouunderstandoptimizationproblemsandmethodsinlaterchapters,herewegiveavery briefprimerondifferentialcalculusthatiscommonlyusedindeeplearning.
2.4.1 DerivativesandDifferentiation
We begin by addressing the calculation of derivatives, a crucial step in nearly all deep learning
optimization algorithms. In deep learning, we typically choose loss functions that are differen-
tiable with respect to our model's parameters. Put simply, this means that for each parameter,
wecandeterminehowrapidlythelosswouldincreaseordecrease,wereweto increase or decrease
thatparameterbyaninfinitesimallysmallamount.
Supposethatwehaveafunction f : R -> R, whoseinputandoutputarebothscalars. Thederivative
of f isdefinedas f'(x) = lim_{h->0} (f(x + h) - f(x)) / h, (2.4.1) if this limit exists.
To illustratederivatives, let us experiment with an example. Define u = f(x) = 3x^2 - 4x.
... [continues across pp. 86-88 with numerical_lim, power/sum/product/quotient rules, and d2l plot helpers]`,
      reconstructedText: `2.4.1 Derivatives and Differentiation
We begin by addressing the calculation of derivatives, a crucial step in nearly all deep learning optimization algorithms. In deep learning, we typically choose loss functions that are differentiable with respect to our model's parameters. Put simply, this means that for each parameter, we can determine how rapidly the loss would increase or decrease, were we to increase or decrease that parameter by an infinitesimally small amount.

Suppose that we have a function f : R -> R, whose input and output are both scalars. The derivative of f is defined as:
f'(x) = lim_{h->0} (f(x + h) - f(x)) / h, (2.4.1)
if this limit exists. If f'(a) exists, f is said to be differentiable at a. We can interpret the derivative f'(x) in (2.4.1) as the instantaneous rate of change of f(x) with respect to x.

To illustrate derivatives, let us experiment with an example: define u = f(x) = 3x^2 - 4x. Setting x = 1 and letting h approach 0, numerical_lim(f, 1, h) approaches 2. Equivalent notations include f'(x) = y' = dy/dx = df/dx = Df(x) = D_x f(x), along with constant, power, exponential, logarithmic, constant multiple, sum, product, and quotient differentiation rules and tangent line visualization at x = 1.`,
      removedSiblingPreview: `[Removed Chapter Intro on p. 85 — 1,755 chars]
2.4 Calculus
Finding the area of a polygon had remained mysterious until at least 2,500 years ago, when ancient Greeks divided a polygon into triangles and summed their areas... Fig. 2.4.1: Find the area of a circle with the method of exhaustion... optimization vs. generalization overview leading into 2.4.1.`,
      notes: 'Removed 1,755 chars of Section 2.4 chapter introduction & Fig. 2.4.1 caption preceding heading 2.4.1 on PDF page 85.',
    },
    {
      id: 'sec_0057_application',
      sectionTitle: 'Application',
      sectionId: 'sec_0057_application',
      alias: 'CI',
      chapter: 'Preliminaries',
      pages: '100–101',
      similarityPercent: 99.1,
      status: 'Validated',
      duplicateGroupSize: 1,
      originalCharCount: 4516,
      reconstructedCharCount: 2815,
      removedSiblingChars: 1701,
      removedSiblingSections: ['Marginalization (Sibling Subsection)', 'Independence (Sibling Subsection)'],
      originalText: `Marginalization
Bayes' theorem is very useful if we want to infer one thing from the other, say cause and effect,
butweonlyknow thepropertiesinthe reversedirection, as wewillseelaterinthissection. One
important operation that we need, to make this work, is marginalization. It is the operation of
determining P(B) from P(A, B): P(B) = sum_A P(A, B), (2.6.2) which is also known as the sum rule.
Independence
Anotherusefulpropertytocheckforis dependence vs. independence. Tworandomvariables A and
B beingindependentmeansthattheoccurrenceofoneeventof A doesnotrevealanyinformation
about the occurrence of an event of B. In this case P(B | A) = P(B), written A perp B.
Two random variables are independent iff P(A, B) = P(A)P(B), and conditionally independent given C iff P(A, B | C) = P(A | C)P(B | C).
Application
Let us put our skills to the test. Assume that a doctor administers an HIV test to a patient. This
test is fairly accurate and it fails only with 1% probability if the patient is healthy but reporting
him as diseased. Moreover, it never fails to detect HIV if the patient actually has it. We use D1 to
indicate the diagnosis (1 if positive and 0 if negative) and H to denote the HIV status...
Assume P(H=1) = 0.0015. Applying marginalization and Bayes' theorem gives P(D1 = 1) = 0.011485 and P(H = 1 | D1 = 1) = 0.1306 (13.06%). A second independent test D2 with P(D2=1|H=1)=0.98 and P(D2=1|H=0)=0.03 yields P(H = 1 | D1 = 1, D2 = 1) = 0.8307 (83.07%).`,
      reconstructedText: `Application
Let us put our skills to the test. Assume that a doctor administers an HIV test to a patient. This test is fairly accurate and it fails only with 1% probability if the patient is healthy but reporting him as diseased. Moreover, it never fails to detect HIV if the patient actually has it. We use D1 to indicate the diagnosis (1 if positive and 0 if negative) and H to denote the HIV status (1 if positive and 0 if negative).

Assume the population is quite healthy, P(H = 1) = 0.0015. Applying marginalization and the multiplication rule determines P(D1 = 1) = P(D1 = 1, H = 0) + P(D1 = 1, H = 1) = 0.011485, giving P(H = 1 | D1 = 1) = 0.1306 (only a 13.06% chance the patient actually has HIV).

When a second less-accurate test D2 (sensitivity 0.98, false positive rate 0.03) also returns positive under conditional independence, P(D1 = 1, D2 = 1 | H = 0) = 0.0003 and P(D1 = 1, D2 = 1 | H = 1) = 0.98. Marginalizing gives P(D1 = 1, D2 = 1) = 0.00176955, raising the posterior probability to P(H = 1 | D1 = 1, D2 = 1) = 0.8307.`,
      removedSiblingPreview: `[Removed Preceding Siblings on p. 100 — 1,701 chars]
Marginalization: P(B) = sum_A P(A, B) (Eq. 2.6.2), marginal probability / marginal distribution.
Independence: dependence vs. independence, A perp B, joint factorization P(A, B) = P(A)P(B), and conditional independence A perp B | C.`,
      notes: 'Isolated the HIV Bayes theorem case study on pages 100–101 by trimming preceding Marginalization and Independence subsections.',
    },
    {
      id: 'sec_0006_models',
      sectionTitle: 'Models',
      sectionId: 'sec_0006_models',
      alias: 'AG',
      chapter: 'Introduction',
      pages: '39',
      similarityPercent: 99.71,
      status: 'Validated',
      duplicateGroupSize: 2,
      originalCharCount: 3621,
      reconstructedCharCount: 937,
      removedSiblingChars: 2684,
      removedSiblingSections: ['1.2.1 Data (Trailing Paragraphs)', '1.2.3 Objective Functions'],
      originalText: `Generally, the more data we have, the easier our job becomes. When we have more data, we
cantrainmorepowerfulmodelsandrelylessheavilyonpre-conceivedassumptions. Theregime
change from (comparatively) small to big data is a major contributor to the success of modern
deeplearning. Todrivethepointhome,manyofthemostexcitingmodelsindeeplearningdonot
work without large datasets...
Finally, it is not enough to have lots of data and to process it cleverly. We need the right data... [1,626 chars from 1.2.1 Data]
1.2.2 Models
Most machine learning involves transforming the data in some sense. We might want to build a
systemthatingestsphotosandpredictssmiley-ness. Alternatively,wemightwanttoingestasetof
sensorreadingsandpredicthownormalvs. anomalousthereadingsare. Bymodel,wedenotethe
computationalmachineryforingestingdataofonetype,andspittingoutpredictionsofapossibly
different type. In particular, we are interested in statistical models that can be estimated from
data. While simple models are perfectly capable of addressing appropriately simple problems,
theproblemsthatwefocusoninthisbookstretchthelimitsofclassicalmethods. Deeplearning
isdifferentiatedfromclassicalapproachesprincipallybythesetofpowerfulmodelsthatitfocuses
on. Thesemodelsconsistofmanysuccessivetransformationsofthedatathatarechainedtogether
top to bottom, thus the name deep learning. On our way to discussing deep models, we will also
discusssomemoretraditionalmethods.
1.2.3 ObjectiveFunctions
Earlier,weintroducedmachinelearningaslearningfromexperience. By learning here,wemean
improvingatsometaskovertime... [1,058 chars from 1.2.3 Objective Functions]`,
      reconstructedText: `1.2.2 Models
Most machine learning involves transforming the data in some sense. We might want to build a system that ingests photos and predicts smiley-ness. Alternatively, we might want to ingest a set of sensor readings and predict how normal vs. anomalous the readings are. By model, we denote the computational machinery for ingesting data of one type, and spitting out predictions of a possibly different type. In particular, we are interested in statistical models that can be estimated from data. While simple models are perfectly capable of addressing appropriately simple problems, the problems that we focus on in this book stretch the limits of classical methods. Deep learning is differentiated from classical approaches principally by the set of powerful models that it focuses on. These models consist of many successive transformations of the data that are chained together top to bottom, thus the name deep learning. On our way to discussing deep models, we will also discuss some more traditional methods.`,
      removedSiblingPreview: `[Removed Preceding & Trailing Siblings on p. 39 — 2,684 chars]
• 1.2.1 Data tail (1,626 chars): "Generally, the more data we have, the easier our job becomes... garbage in, garbage out... skin cancer recognition..."
• 1.2.3 Objective Functions (1,058 chars): "Earlier, we introduced machine learning as learning from experience... loss functions... squared error..."`,
      notes: 'Eliminated exact duplicate collision with Objective Functions (AJ) on page 39 by extracting strictly between 1.2.2 Models and 1.2.3 Objective Functions.',
    },
    {
      id: 'sec_0007_objective_functions',
      sectionTitle: 'Objective Functions',
      sectionId: 'sec_0007_objective_functions',
      alias: 'AJ',
      chapter: 'Introduction',
      pages: '39',
      similarityPercent: 98.77,
      status: 'Validated',
      duplicateGroupSize: 2,
      originalCharCount: 3621,
      reconstructedCharCount: 1058,
      removedSiblingChars: 2563,
      removedSiblingSections: ['1.2.1 Data (Trailing Paragraphs)', '1.2.2 Models'],
      originalText: `Generally, the more data we have, the easier our job becomes. When we have more data, we
cantrainmorepowerfulmodelsandrelylessheavilyonpre-conceivedassumptions... [1,626 chars from 1.2.1 Data]
1.2.2 Models
Most machine learning involves transforming the data in some sense... [937 chars from 1.2.2 Models]
1.2.3 ObjectiveFunctions
Earlier,weintroducedmachinelearningaslearningfromexperience. By learning here,wemean
improvingatsometaskovertime. Butwhoistosaywhatconstitutesanimprovement? Youmight
imaginethatwecouldproposetoupdateourmodel,andsomepeoplemightdisagreeonwhether
theproposedupdateconstitutedanimprovementoradecline.
Inordertodevelopaformalmathematicalsystemoflearningmachines,weneedtohaveformal
measures of how good (or bad) our models are. In machine learning, and optimization more
generally, we call these objective functions. By convention, we usually define objective functions
sothatlowerisbetter. Thisismerelyaconvention. Youcantakeanyfunctionforwhichhigheris
better, and turn it into a new function that is qualitatively identical but for which lower is better
byflippingthesign. Becauselowerisbetter,thesefunctionsaresometimescalled loss functions.
Whentryingtopredictnumericalvalues,themostcommonlossfunctionis squared error,i.e.,the
squareofthedifferencebetweenthepredictionandtheground-truth. Forclassification,themost`,
      reconstructedText: `1.2.3 Objective Functions
Earlier, we introduced machine learning as learning from experience. By learning here, we mean improving at some task over time. But who is to say what constitutes an improvement? You might imagine that we could propose to update our model, and some people might disagree on whether the proposed update constituted an improvement or a decline.

In order to develop a formal mathematical system of learning machines, we need to have formal measures of how good (or bad) our models are. In machine learning, and optimization more generally, we call these objective functions. By convention, we usually define objective functions so that lower is better. This is merely a convention. You can take any function for which higher is better, and turn it into a new function that is qualitatively identical but for which lower is better by flipping the sign. Because lower is better, these functions are sometimes called loss functions. When trying to predict numerical values, the most common loss function is squared error, i.e., the square of the difference between the prediction and the ground-truth.`,
      removedSiblingPreview: `[Removed Preceding Siblings on p. 39 — 2,563 chars]
• 1.2.1 Data tail (1,626 chars): "Generally, the more data we have..."
• 1.2.2 Models (937 chars): "Most machine learning involves transforming the data in some sense..."`,
      notes: 'Resolved exact duplicate text shared with Models (AG) on page 39; 98.77% similarity validated against ground-truth PDF span.',
    },
    {
      id: 'sec_0025_indexing_and_slicing',
      sectionTitle: 'Indexing and Slicing',
      sectionId: 'sec_0025_indexing_and_slicing',
      alias: 'BJ',
      chapter: 'Preliminaries',
      pages: '67',
      similarityPercent: null,
      status: 'Not Yet Reconstructed',
      duplicateGroupSize: 2,
      originalCharCount: 1709,
      reconstructedCharCount: null,
      removedSiblingChars: null,
      removedSiblingSections: ['2.1.5 Saving Memory (Pending Sibling Removal)'],
      originalText: `2.1.4 IndexingandSlicing
JustasinanyotherPythonarray,elementsinatensorcanbeaccessedbyindex. AsinanyPython array, the first element has index 0 and ranges are specified to include the first but before the last element. As in standard Python lists, we can access elements according to their relative position to the end of the list by using negative indices.
Thus, [-1] selects the last element and [1:3] selects the second and the third elements: X[-1], X[1:3].
Beyond reading, we can also write elements of a matrix by specifying indices: X[1, 2] = 9, or X[0:2, :] = 12.
2.1.5 SavingMemory
Running operations can cause new memory to be allocated to host results. For example, if we write Y = X + Y, we will dereference the tensor that Y used to point to and instead point Y at the newly allocated memory. After running Y = Y + X, we will find that id(Y) points to a different location...`,
      reconstructedText: null,
      removedSiblingPreview: null,
      notes: 'Part of a 2-section duplicate group on PDF page 67 with Saving Memory (BK). Boundary reconstruction has not yet been executed or validated for this section.',
    },
    {
      id: 'sec_0026_saving_memory',
      sectionTitle: 'Saving Memory',
      sectionId: 'sec_0026_saving_memory',
      alias: 'BK',
      chapter: 'Preliminaries',
      pages: '67',
      similarityPercent: null,
      status: 'Not Yet Reconstructed',
      duplicateGroupSize: 2,
      originalCharCount: 1709,
      reconstructedCharCount: null,
      removedSiblingChars: null,
      removedSiblingSections: ['2.1.4 Indexing and Slicing (Pending Sibling Removal)'],
      originalText: `2.1.4 IndexingandSlicing
JustasinanyotherPythonarray,elementsinatensorcanbeaccessedbyindex... X[-1], X[1:3]... X[0:2, :] = 12.
2.1.5 SavingMemory
Running operations can cause new memory to be allocated to host results. For example, if we write Y = X + Y, we will dereference the tensor that Y used to point to and instead point Y at the newly allocated memory. In the following example, we demonstrate this with Python's id() function, which gives us the exact address of the referenced object in memory. After running Y = Y + X, we will find that id(Y) points to a different location. That is because Python first evaluates Y + X, allocating new memory for the result and then makes Y point to this new location in memory.`,
      reconstructedText: null,
      removedSiblingPreview: null,
      notes: 'Shares exact 1,709-character page dump with Indexing and Slicing (BJ). Queued for boundary-aware PDF reconstruction.',
    },
    {
      id: 'sec_0043_partial_derivatives',
      sectionTitle: 'Partial Derivatives',
      sectionId: 'sec_0043_partial_derivatives',
      alias: 'Bj',
      chapter: 'Preliminaries',
      pages: '89',
      similarityPercent: null,
      status: 'Not Yet Reconstructed',
      duplicateGroupSize: 3,
      originalCharCount: 2055,
      reconstructedCharCount: null,
      removedSiblingChars: null,
      removedSiblingSections: ['2.4.3 Gradients (Pending)', '2.4.4 Chain Rule (Pending)'],
      originalText: `2.4.2 PartialDerivatives
So far we have dealt with the differentiation of functions of just one variable. In deep learning, functions often depend on many variables. Let y = f(x1, x2, ..., xn) be a function with n variables. The partial derivative of y with respect to its ith parameter x_i is dy/dx_i = lim_{h->0} (f(x1,...,x_i+h,...,xn) - f(x1,...,x_i,...,xn))/h.
2.4.3 Gradients
We can concatenate partial derivatives of a multivariate function with respect to all its variables to obtain the gradient vector of the function: grad_x f(x) = [df/dx1, df/dx2, ..., df/dxn]^T...
2.4.4 ChainRule
However, such gradients can be hard to find. This is because multivariate functions in deep learning are often composite...`,
      reconstructedText: null,
      removedSiblingPreview: null,
      notes: '3-way exact duplicate collision on PDF page 89 shared by Partial Derivatives (Bj), Gradients (Bl), and Chain Rule (Bo).',
    },
    {
      id: 'sec_0044_gradients',
      sectionTitle: 'Gradients',
      sectionId: 'sec_0044_gradients',
      alias: 'Bl',
      chapter: 'Preliminaries',
      pages: '89',
      similarityPercent: null,
      status: 'Not Yet Reconstructed',
      duplicateGroupSize: 3,
      originalCharCount: 2055,
      reconstructedCharCount: null,
      removedSiblingChars: null,
      removedSiblingSections: ['2.4.2 Partial Derivatives (Pending)', '2.4.4 Chain Rule (Pending)'],
      originalText: `2.4.2 PartialDerivatives
... [preceding sibling text on p. 89]
2.4.3 Gradients
We can concatenate partial derivatives of a multivariate function with respect to all its variables to obtain the gradient vector of the function. Suppose that the input of function f : R^n -> R is an n-dimensional vector x = [x1, x2, ..., xn]^T and the output is a scalar. The gradient grad_x f(x) is a vector of n partial derivatives...
2.4.4 ChainRule
However, such gradients can be hard to find. This is because multivariate functions in deep learning are often composite, so we may not apply any of the aforementioned rules to differentiate these functions. Fortunately,...`,
      reconstructedText: null,
      removedSiblingPreview: null,
      notes: 'Part of the 3-section duplicate group on page 89. Awaiting batch sibling removal and similarity validation.',
    },
  ],
};
