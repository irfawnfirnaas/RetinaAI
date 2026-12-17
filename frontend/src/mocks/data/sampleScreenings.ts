import type { ScreeningRecord } from '@/types/screening';
import { RESEARCH_DISCLAIMER_TEXT } from '@/utils/drMetadata';

/**
 * Neutral non-diagnostic sample fundus-field reference SVG (no artificial lesion masks)
 * used strictly in Mock/Development mode so interactive image viewer controls (zoom/pan/reset)
 * can be demonstrated before the FastAPI backend is connected.
 */
function createSampleFundusReferenceSvg(label: string): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640">
    <rect width="640" height="640" fill="#090D16"/>
    <defs>
      <radialGradient id="fundusField" cx="50%" cy="50%" r="48%">
        <stop offset="0%" stop-color="#3B231A"/>
        <stop offset="72%" stop-color="#281611"/>
        <stop offset="96%" stop-color="#170C09"/>
        <stop offset="100%" stop-color="#090D16"/>
      </radialGradient>
    </defs>
    <circle cx="320" cy="320" r="275" fill="url(#fundusField)" stroke="#1E293B" stroke-width="2"/>
    <circle cx="215" cy="315" r="34" fill="#E8B87D" opacity="0.28"/>
    <circle cx="348" cy="322" r="18" fill="#180D0A" opacity="0.45"/>
    <text x="320" y="565" text-anchor="middle" fill="#94A3B8" font-family="sans-serif" font-size="14" font-weight="600">
      SAMPLE REFERENCE FIELD (${label}) — NOT PATIENT DATA
    </text>
  </svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

export const SAMPLE_SCREENING_RECORDS: ScreeningRecord[] = [
  {
    screening_id: 'SCR-2026-0104',
    created_at: '2026-12-14T10:15:00Z',
    updated_at: '2026-12-14T10:15:18Z',
    status: 'completed',
    image_filename: 'sample_fundus_0104.png',
    image_quality: 'acceptable',
    image_quality_notes: 'Centered macula and optic disc with adequate illumination.',
    images: {
      original_url: createSampleFundusReferenceSvg('SCR-2026-0104'),
      thumbnail_url: createSampleFundusReferenceSvg('SCR-2026-0104'),
      width: 1024,
      height: 1024,
    },
    model_version: 'efficientnet-b3-v1.0.0 / unet-lesion-v1.0.0',
    is_sample_data: true,
    classification: {
      predicted_grade: 2,
      severity_label: 'Moderate DR',
      dr_present: true,
      confidence: 0.84,
      uncertainty: 0.16,
      model_version: 'efficientnet-b3-v1.0.0',
      grade_probabilities: {
        0: 0.03,
        1: 0.08,
        2: 0.84,
        3: 0.04,
        4: 0.01,
      },
    },
    lesion_segmentation: {
      model_version: 'unet-lesion-v1.0.0',
      combined_overlay_url: null,
      classes: {
        microaneurysms: {
          lesion_class: 'microaneurysms',
          available: false,
          detected: null,
          coverage_percent: null,
          mask_url: null,
        },
        hemorrhages: {
          lesion_class: 'hemorrhages',
          available: false,
          detected: null,
          coverage_percent: null,
          mask_url: null,
        },
        hard_exudates: {
          lesion_class: 'hard_exudates',
          available: false,
          detected: null,
          coverage_percent: null,
          mask_url: null,
        },
        soft_exudates: {
          lesion_class: 'soft_exudates',
          available: false,
          detected: null,
          coverage_percent: null,
          mask_url: null,
        },
      },
    },
    grad_cam: {
      available: false,
      heatmap_url: null,
      overlay_url: null,
      target_layer: 'top_conv',
      model_version: 'efficientnet-b3-v1.0.0',
      unavailable_reason:
        'Sample Mode: Grad-CAM heatmap images are generated dynamically when connected to the FastAPI backend.',
    },
  },
  {
    screening_id: 'SCR-2026-0103',
    created_at: '2026-12-13T16:40:00Z',
    updated_at: '2026-12-13T16:40:14Z',
    status: 'completed',
    image_filename: 'sample_fundus_0103.jpg',
    image_quality: 'acceptable',
    image_quality_notes: 'Clear retinal vasculature; minimal peripheral vignetting.',
    images: {
      original_url: createSampleFundusReferenceSvg('SCR-2026-0103'),
      thumbnail_url: createSampleFundusReferenceSvg('SCR-2026-0103'),
      width: 1536,
      height: 1536,
    },
    model_version: 'efficientnet-b3-v1.0.0 / unet-lesion-v1.0.0',
    is_sample_data: true,
    classification: {
      predicted_grade: 0,
      severity_label: 'No DR',
      dr_present: false,
      confidence: 0.93,
      uncertainty: 0.07,
      model_version: 'efficientnet-b3-v1.0.0',
      grade_probabilities: {
        0: 0.93,
        1: 0.05,
        2: 0.01,
        3: 0.01,
        4: 0.0,
      },
    },
    lesion_segmentation: null,
    grad_cam: {
      available: false,
      heatmap_url: null,
      overlay_url: null,
      target_layer: 'top_conv',
      model_version: 'efficientnet-b3-v1.0.0',
      unavailable_reason:
        'Sample Mode: Connect the FastAPI inference server to retrieve real Grad-CAM heatmaps.',
    },
  },
  {
    screening_id: 'SCR-2026-0102',
    created_at: '2026-12-12T14:22:00Z',
    updated_at: '2026-12-12T14:22:19Z',
    status: 'completed',
    image_filename: 'sample_fundus_0102.png',
    image_quality: 'borderline',
    image_quality_notes: 'Mild haze detected in superior quadrant; review quality carefully.',
    images: {
      original_url: createSampleFundusReferenceSvg('SCR-2026-0102'),
      thumbnail_url: createSampleFundusReferenceSvg('SCR-2026-0102'),
      width: 1024,
      height: 1024,
    },
    model_version: 'efficientnet-b3-v1.0.0 / unet-lesion-v1.0.0',
    is_sample_data: true,
    classification: {
      predicted_grade: 3,
      severity_label: 'Severe DR',
      dr_present: true,
      confidence: 0.78,
      uncertainty: 0.22,
      model_version: 'efficientnet-b3-v1.0.0',
      grade_probabilities: {
        0: 0.01,
        1: 0.04,
        2: 0.12,
        3: 0.78,
        4: 0.05,
      },
    },
    lesion_segmentation: null,
    grad_cam: {
      available: false,
      heatmap_url: null,
      overlay_url: null,
      target_layer: 'top_conv',
      model_version: 'efficientnet-b3-v1.0.0',
      unavailable_reason: 'Grad-CAM artifact unavailable in offline sample dataset.',
    },
  },
  {
    screening_id: 'SCR-2026-0101',
    created_at: '2026-12-11T09:05:00Z',
    updated_at: '2026-12-11T09:05:21Z',
    status: 'completed',
    image_filename: 'sample_fundus_0101.jpg',
    image_quality: 'acceptable',
    images: {
      original_url: createSampleFundusReferenceSvg('SCR-2026-0101'),
      thumbnail_url: createSampleFundusReferenceSvg('SCR-2026-0101'),
      width: 1280,
      height: 1280,
    },
    model_version: 'efficientnet-b3-v1.0.0 / unet-lesion-v1.0.0',
    is_sample_data: true,
    classification: {
      predicted_grade: 1,
      severity_label: 'Mild DR',
      dr_present: true,
      confidence: 0.76,
      uncertainty: 0.24,
      model_version: 'efficientnet-b3-v1.0.0',
      grade_probabilities: {
        0: 0.14,
        1: 0.76,
        2: 0.08,
        3: 0.02,
        4: 0.0,
      },
    },
    lesion_segmentation: null,
    grad_cam: null,
  },
  {
    screening_id: 'SCR-2026-0100',
    created_at: '2026-12-10T11:50:00Z',
    updated_at: '2026-12-10T11:50:25Z',
    status: 'completed',
    image_filename: 'sample_fundus_0100.png',
    image_quality: 'acceptable',
    images: {
      original_url: createSampleFundusReferenceSvg('SCR-2026-0100'),
      thumbnail_url: createSampleFundusReferenceSvg('SCR-2026-0100'),
      width: 1024,
      height: 1024,
    },
    model_version: 'efficientnet-b3-v1.0.0 / unet-lesion-v1.0.0',
    is_sample_data: true,
    classification: {
      predicted_grade: 4,
      severity_label: 'Proliferative DR',
      dr_present: true,
      confidence: 0.89,
      uncertainty: 0.11,
      model_version: 'efficientnet-b3-v1.0.0',
      grade_probabilities: {
        0: 0.0,
        1: 0.01,
        2: 0.03,
        3: 0.07,
        4: 0.89,
      },
    },
    lesion_segmentation: null,
    grad_cam: null,
  },
  {
    screening_id: 'SCR-2026-0099',
    created_at: '2026-12-09T17:30:00Z',
    updated_at: '2026-12-09T17:30:04Z',
    status: 'failed',
    error_message: 'Image failed automated fundus quality check (excessive motion blur).',
    image_filename: 'sample_blurry_0099.jpg',
    image_quality: 'ungradable',
    image_quality_notes: 'Insufficient vessel contrast for reliable inference.',
    images: {
      original_url: null,
      thumbnail_url: null,
      width: null,
      height: null,
    },
    model_version: 'efficientnet-b3-v1.0.0',
    is_sample_data: true,
    classification: null,
    lesion_segmentation: null,
    grad_cam: null,
  },
  {
    screening_id: 'SCR-2026-0098',
    created_at: '2026-12-09T15:10:00Z',
    updated_at: '2026-12-09T15:10:02Z',
    status: 'processing',
    status_message: 'Running U-Net lesion segmentation pipeline…',
    image_filename: 'sample_fundus_0098.png',
    image_quality: 'acceptable',
    images: {
      original_url: createSampleFundusReferenceSvg('SCR-2026-0098'),
      thumbnail_url: createSampleFundusReferenceSvg('SCR-2026-0098'),
      width: 1024,
      height: 1024,
    },
    model_version: null,
    is_sample_data: true,
    classification: null,
    lesion_segmentation: null,
    grad_cam: null,
  },
];

export const SAMPLE_REPORT_DISCLAIMER = RESEARCH_DISCLAIMER_TEXT;
