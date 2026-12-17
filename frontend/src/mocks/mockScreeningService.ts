import type {
  ApiError,
  CreateScreeningResponse,
  PaginatedScreeningsResponse,
  ScreeningQueryParams,
} from '@/types/api';
import type {
  DRGrade,
  GradCamResult,
  HealthStatus,
  ProcessingStatus,
  ScreeningListItem,
  ScreeningRecord,
  ScreeningReport,
} from '@/types/screening';
import { SAMPLE_REPORT_DISCLAIMER, SAMPLE_SCREENING_RECORDS } from './data/sampleScreenings';

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export const mockScreeningService = {
  async checkHealth(): Promise<HealthStatus> {
    await delay(120);
    return {
      status: 'healthy',
      mode: 'mock',
      service_name: 'RetinaAI Sample Dataset Mode',
      version: 'mock-1.0',
      checked_at: new Date().toISOString(),
      message: 'Running with isolated development sample records. Live AI inference requires FastAPI.',
    };
  },

  /**
   * Strict non-simulation policy:
   * Never fabricate AI predictions or lesion masks for newly uploaded user images in mock mode.
   */
  async createScreening(
    _file: File,
    onProgress?: (percent: number) => void,
  ): Promise<CreateScreeningResponse> {
    if (onProgress) onProgress(35);
    await delay(250);
    if (onProgress) onProgress(70);
    await delay(250);
    const err: ApiError = {
      status: 503,
      code: 'BACKEND_UNAVAILABLE_IN_MOCK_MODE',
      message:
        'Live AI inference is disabled in Sample Data Mode (VITE_USE_MOCK_API=true). RetinaAI will not simulate fake predictions for uploaded images. Connect the FastAPI backend and set VITE_USE_MOCK_API=false to run real model screening.',
    };
    throw err;
  },

  async getScreeningById(screeningId: string): Promise<ScreeningRecord> {
    await delay(180);
    const found = SAMPLE_SCREENING_RECORDS.find((item) => item.screening_id === screeningId);
    if (!found) {
      const err: ApiError = {
        status: 404,
        code: 'SCREENING_NOT_FOUND',
        message: `Screening record "${screeningId}" was not found in the sample dataset.`,
      };
      throw err;
    }
    return found;
  },

  async listScreenings(params: ScreeningQueryParams = {}): Promise<PaginatedScreeningsResponse> {
    await delay(180);
    const page = Math.max(1, params.page ?? 1);
    const pageSize = Math.max(1, params.page_size ?? 10);
    const searchLower = (params.search ?? '').trim().toLowerCase();

    const gradeDistribution: Record<DRGrade, number> = { 0: 0, 1: 0, 2: 0, 3: 0, 4: 0 };
    const statusCounts: Record<ProcessingStatus, number> = {
      queued: 0,
      processing: 0,
      completed: 0,
      failed: 0,
    };

    for (const record of SAMPLE_SCREENING_RECORDS) {
      statusCounts[record.status] += 1;
      if (record.classification?.predicted_grade !== null && record.classification?.predicted_grade !== undefined) {
        gradeDistribution[record.classification.predicted_grade] += 1;
      }
    }

    const filtered = SAMPLE_SCREENING_RECORDS.filter((record) => {
      if (searchLower) {
        const matchId = record.screening_id.toLowerCase().includes(searchLower);
        const matchFile = (record.image_filename ?? '').toLowerCase().includes(searchLower);
        if (!matchId && !matchFile) return false;
      }
      if (params.status && params.status !== 'all' && record.status !== params.status) {
        return false;
      }
      if (
        params.grade !== undefined &&
        params.grade !== 'all' &&
        record.classification?.predicted_grade !== params.grade
      ) {
        return false;
      }
      return true;
    });

    const total = filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const start = (page - 1) * pageSize;
    const paged = filtered.slice(start, start + pageSize);

    const items: ScreeningListItem[] = paged.map((record) => ({
      screening_id: record.screening_id,
      created_at: record.created_at,
      status: record.status,
      image_quality: record.image_quality,
      predicted_grade: record.classification?.predicted_grade ?? null,
      severity_label: record.classification?.severity_label ?? null,
      dr_present: record.classification?.dr_present ?? null,
      model_version: record.model_version,
      thumbnail_url: record.images.thumbnail_url ?? null,
      is_sample_data: true,
    }));

    return {
      items,
      total,
      page,
      page_size: pageSize,
      total_pages: totalPages,
      grade_distribution: gradeDistribution,
      status_counts: statusCounts,
    };
  },

  async getScreeningReport(screeningId: string): Promise<ScreeningReport> {
    const record = await this.getScreeningById(screeningId);
    return {
      report_id: `RPT-${record.screening_id}`,
      screening_id: record.screening_id,
      generated_at: new Date().toISOString(),
      screening_date: record.created_at,
      image_quality: record.image_quality,
      image_quality_notes: record.image_quality_notes,
      model_version: record.model_version,
      classification: record.classification,
      lesion_segmentation: record.lesion_segmentation,
      grad_cam: record.grad_cam,
      original_image_url: record.images.original_url,
      disclaimer: SAMPLE_REPORT_DISCLAIMER,
      download_pdf_url: null,
      is_sample_data: true,
    };
  },

  async getGradCamForClass(_screeningId: string, targetClass: DRGrade): Promise<GradCamResult> {
    await delay(120);
    return {
      available: false,
      heatmap_url: null,
      overlay_url: null,
      target_layer: 'conv_head',
      target_class: targetClass,
      model_version: null,
      unavailable_reason:
        'Dynamic class-specific Grad-CAM generation requires live FastAPI inference.',
    };
  },
};
