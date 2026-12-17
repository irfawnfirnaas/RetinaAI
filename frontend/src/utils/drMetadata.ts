import type { DRGrade, ImageQualityStatus, LesionClassKey, ProcessingStatus } from '@/types/screening';

export interface GradeMetadata {
  grade: DRGrade;
  label: string;
  shortLabel: string;
  clinicalSummary: string;
  interpretationText: string;
  reviewRecommendation: string;
  badgeTone: 'neutral' | 'info' | 'warning' | 'danger' | 'critical';
  chartColor: string;
}

export const DR_GRADE_METADATA: Record<DRGrade, GradeMetadata> = {
  0: {
    grade: 0,
    label: 'No DR',
    shortLabel: 'Grade 0 · No DR',
    clinicalSummary: 'No visible diabetic retinopathy lesions detected on the submitted fundus image.',
    interpretationText:
      'The screening model found no characteristic diabetic retinopathy findings (such as microaneurysms, hemorrhages, or exudates).',
    reviewRecommendation:
      'Maintain routine periodic retinal screening schedules as advised by an eye-care specialist. Confirm research screening findings independently.',
    badgeTone: 'neutral',
    chartColor: '#22C55E',
  },
  1: {
    grade: 1,
    label: 'Mild DR',
    shortLabel: 'Grade 1 · Mild DR',
    clinicalSummary: 'Early-stage non-proliferative findings characterized predominantly by microaneurysms.',
    interpretationText:
      'Model output indicates mild non-proliferative diabetic retinopathy features, typically limited to isolated microaneurysms.',
    reviewRecommendation:
      'Recommend evaluation by an ophthalmologist or qualified retinal grader to verify early vascular changes and determine follow-up cadence.',
    badgeTone: 'info',
    chartColor: '#84CC16',
  },
  2: {
    grade: 2,
    label: 'Moderate DR',
    shortLabel: 'Grade 2 · Moderate DR',
    clinicalSummary: 'More than microaneurysms alone, including retinal hemorrhages or exudates below severe thresholds.',
    interpretationText:
      'Model output suggests moderate non-proliferative changes, consistent with multiple vascular lesions or exudative deposits.',
    reviewRecommendation:
      'Prompt review by a licensed ophthalmologist is recommended to assess progression risk and evaluate macular involvement.',
    badgeTone: 'warning',
    chartColor: '#EAB308',
  },
  3: {
    grade: 3,
    label: 'Severe DR',
    shortLabel: 'Grade 3 · Severe DR',
    clinicalSummary: 'Extensive intraretinal hemorrhages, venous beading, or intraretinal microvascular abnormalities.',
    interpretationText:
      'Model output indicates advanced non-proliferative diabetic retinopathy features associated with elevated risk of neovascular progression.',
    reviewRecommendation:
      'Urgent specialist ophthalmology consultation is strongly recommended for comprehensive dilated fundus examination and clinical management.',
    badgeTone: 'danger',
    chartColor: '#F97316',
  },
  4: {
    grade: 4,
    label: 'Proliferative DR',
    shortLabel: 'Grade 4 · Proliferative DR',
    clinicalSummary: 'Advanced diabetic retinopathy marked by neovascularization or vitreous/preretinal hemorrhage.',
    interpretationText:
      'Model output aligns with proliferative diabetic retinopathy indicators, representing the highest severity tier in the 5-grade scale.',
    reviewRecommendation:
      'Immediate ophthalmology referral and clinical evaluation are warranted. Do not rely on this research prototype for diagnostic or treatment decisions.',
    badgeTone: 'critical',
    chartColor: '#EF4444',
  },
};

export interface LesionMetadata {
  key: LesionClassKey;
  label: string;
  colorHex: string;
  swatchClass: string;
  description: string;
}

export const LESION_CLASS_METADATA: Record<LesionClassKey, LesionMetadata> = {
  microaneurysms: {
    key: 'microaneurysms',
    label: 'Microaneurysms',
    colorHex: '#EF4444',
    swatchClass: 'bg-lesion-microaneurysm',
    description: 'Small focal saccular outpouchings of retinal capillaries, often the earliest visible sign of DR.',
  },
  hemorrhages: {
    key: 'hemorrhages',
    label: 'Hemorrhages',
    colorHex: '#F97316',
    swatchClass: 'bg-lesion-hemorrhage',
    description: 'Dot, blot, or flame-shaped intraretinal bleeding resulting from weakened retinal vessels.',
  },
  hard_exudates: {
    key: 'hard_exudates',
    label: 'Hard Exudates',
    colorHex: '#EAB308',
    swatchClass: 'bg-lesion-hardExudate',
    description: 'Well-demarcated yellowish lipid and protein deposits leaking from compromised capillaries.',
  },
  soft_exudates: {
    key: 'soft_exudates',
    label: 'Soft Exudates',
    colorHex: '#06B6D4',
    swatchClass: 'bg-lesion-softExudate',
    description: 'Fluffy, pale retinal nerve fiber layer infarcts (cotton-wool spots) indicating focal ischemia.',
  },
};

export const LESION_CLASS_ORDER: LesionClassKey[] = [
  'microaneurysms',
  'hemorrhages',
  'hard_exudates',
  'soft_exudates',
];

export const LESION_CARD_CLASS: Record<LesionClassKey, string> = {
  microaneurysms: 'lesion-ma',
  hemorrhages: 'lesion-he',
  hard_exudates: 'lesion-hard-exudate',
  soft_exudates: 'lesion-soft-exudate',
};

export const SEVERITY_CARD_CLASS: Record<DRGrade, string> = {
  0: 'severity-grade-0',
  1: 'severity-grade-1',
  2: 'severity-grade-2',
  3: 'severity-grade-3',
  4: 'severity-grade-4',
};

export const PROCESSING_STATUS_LABELS: Record<ProcessingStatus, string> = {
  queued: 'Queued',
  processing: 'Processing',
  completed: 'Completed',
  failed: 'Failed',
};

export const IMAGE_QUALITY_LABELS: Record<ImageQualityStatus, string> = {
  acceptable: 'Acceptable Quality',
  borderline: 'Borderline Quality',
  ungradable: 'Ungradable',
  unavailable: 'Unavailable',
};

export const RESEARCH_DISCLAIMER_TEXT =
  'Research Screening Prototype Only: RetinaAI is developed for academic research and demonstration. Model outputs (DR grades, lesion overlays, and Grad-CAM heatmaps) are not clinically validated medical diagnoses and must not replace evaluation by a qualified ophthalmologist.';

export const TOOLTIP_DEFINITIONS = {
  drSeverity:
    'International clinical 5-stage Diabetic Retinopathy scale: Grade 0 (No DR) through Grade 4 (Proliferative DR), classified by EfficientNet-B3.',
  predictionConfidence:
    'Softmax probability assigned to the top predicted DR grade. Higher values indicate stronger model certainty, not clinical diagnostic accuracy.',
  uncertainty:
    'Optional predictive uncertainty score supplied by the backend when calibrated uncertainty estimation is enabled.',
  imageQuality:
    'Automated fundus gradability check assessing focus, illumination, and optic disc/macula visibility before or during inference.',
  gradCam:
    'Gradient-weighted Class Activation Mapping highlights regions influencing EfficientNet-B3 classification. Distinct from pixel-level lesion segmentation.',
  unavailableOutput:
    'This output was not supplied by the backend (or is omitted in Sample Data Mode). RetinaAI never fabricates missing predictions or masks.',
} as const;
