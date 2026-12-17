export type DRGrade = 0 | 1 | 2 | 3 | 4;

export type ProcessingStatus = 'queued' | 'processing' | 'completed' | 'failed';

export type ImageQualityStatus = 'acceptable' | 'borderline' | 'ungradable' | 'unavailable';

export type LesionClassKey =
  | 'microaneurysms'
  | 'hemorrhages'
  | 'hard_exudates'
  | 'soft_exudates';

export interface GradeProbabilities {
  0: number;
  1: number;
  2: number;
  3: number;
  4: number;
}

export interface DRClassificationResult {
  predicted_grade: DRGrade | null;
  severity_label: string | null;
  dr_present: boolean | null;
  grade_probabilities: GradeProbabilities | null;
  confidence: number | null;
  uncertainty: number | null;
  model_version: string | null;
}

export interface LesionClassSummary {
  lesion_class: LesionClassKey;
  available: boolean;
  detected: boolean | null;
  coverage_percent?: number | null;
  mask_url: string | null;
}

export interface LesionSegmentationResult {
  model_version: string | null;
  combined_overlay_url: string | null;
  classes: Record<LesionClassKey, LesionClassSummary>;
}

export interface GradCamResult {
  available: boolean;
  heatmap_url: string | null;
  overlay_url: string | null;
  target_layer: string | null;
  target_class?: DRGrade | null;
  model_version: string | null;
  unavailable_reason?: string | null;
}

export interface ScreeningImages {
  original_url: string | null;
  thumbnail_url?: string | null;
  width?: number | null;
  height?: number | null;
}

export interface ScreeningRecord {
  screening_id: string;
  created_at: string;
  updated_at: string;
  status: ProcessingStatus;
  status_message?: string | null;
  error_message?: string | null;
  image_filename?: string | null;
  image_quality: ImageQualityStatus;
  image_quality_notes?: string | null;
  images: ScreeningImages;
  classification: DRClassificationResult | null;
  lesion_segmentation: LesionSegmentationResult | null;
  grad_cam: GradCamResult | null;
  model_version: string | null;
  processing_duration_seconds?: number | null;
  is_sample_data?: boolean;
}

export interface ScreeningListItem {
  screening_id: string;
  created_at: string;
  status: ProcessingStatus;
  image_quality: ImageQualityStatus;
  predicted_grade: DRGrade | null;
  severity_label: string | null;
  dr_present: boolean | null;
  model_version: string | null;
  thumbnail_url: string | null;
  is_sample_data?: boolean;
}

export interface ScreeningReport {
  report_id: string;
  screening_id: string;
  generated_at: string;
  screening_date: string;
  image_quality: ImageQualityStatus;
  image_quality_notes?: string | null;
  model_version: string | null;
  classification: DRClassificationResult | null;
  lesion_segmentation: LesionSegmentationResult | null;
  grad_cam: GradCamResult | null;
  original_image_url: string | null;
  disclaimer: string;
  download_pdf_url?: string | null;
  is_sample_data?: boolean;
}

export interface HealthStatus {
  status: 'healthy' | 'degraded' | 'offline';
  mode: 'api' | 'mock';
  service_name?: string;
  version?: string;
  checked_at: string;
  message?: string;
}
