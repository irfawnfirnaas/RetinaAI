import type {
  CreateScreeningResponse,
  PaginatedScreeningsResponse,
  ScreeningQueryParams,
} from '@/types/api';
import type { DRGrade, GradCamResult, HealthStatus, ScreeningRecord, ScreeningReport } from '@/types/screening';
import { API_BASE_URL, httpClient } from './httpClient';

/**
 * Resolves relative asset paths returned by FastAPI (e.g. "/static/...") against API_BASE_URL,
 * while preserving absolute http(s) URLs.
 */
export function resolveBackendAssetUrl(url: string | null | undefined): string | null {
  if (!url) return null;
  if (/^(https?:\/\/|blob:|data:)/i.test(url)) return url;
  const normalizedPath = url.startsWith('/') ? url : `/${url}`;
  return `${API_BASE_URL}${normalizedPath}`;
}

function hydrateScreeningUrls(record: ScreeningRecord): ScreeningRecord {
  return {
    ...record,
    images: {
      ...record.images,
      original_url: resolveBackendAssetUrl(record.images?.original_url),
      thumbnail_url: resolveBackendAssetUrl(record.images?.thumbnail_url),
    },
    lesion_segmentation: record.lesion_segmentation
      ? {
          ...record.lesion_segmentation,
          combined_overlay_url: resolveBackendAssetUrl(
            record.lesion_segmentation.combined_overlay_url,
          ),
          classes: {
            microaneurysms: {
              ...record.lesion_segmentation.classes.microaneurysms,
              mask_url: resolveBackendAssetUrl(
                record.lesion_segmentation.classes.microaneurysms?.mask_url,
              ),
            },
            hemorrhages: {
              ...record.lesion_segmentation.classes.hemorrhages,
              mask_url: resolveBackendAssetUrl(
                record.lesion_segmentation.classes.hemorrhages?.mask_url,
              ),
            },
            hard_exudates: {
              ...record.lesion_segmentation.classes.hard_exudates,
              mask_url: resolveBackendAssetUrl(
                record.lesion_segmentation.classes.hard_exudates?.mask_url,
              ),
            },
            soft_exudates: {
              ...record.lesion_segmentation.classes.soft_exudates,
              mask_url: resolveBackendAssetUrl(
                record.lesion_segmentation.classes.soft_exudates?.mask_url,
              ),
            },
          },
        }
      : null,
    grad_cam: record.grad_cam
      ? {
          ...record.grad_cam,
          heatmap_url: resolveBackendAssetUrl(record.grad_cam.heatmap_url),
          overlay_url: resolveBackendAssetUrl(record.grad_cam.overlay_url),
        }
      : null,
  };
}

export const screeningApi = {
  async checkHealth(): Promise<HealthStatus> {
    try {
      const response = await httpClient.get<{ status?: string; service?: string; version?: string }>(
        '/api/v1/health',
      );
      return {
        status: response.data?.status === 'ok' || response.data?.status === 'healthy' ? 'healthy' : 'degraded',
        mode: 'api',
        service_name: response.data?.service ?? 'RetinaAI FastAPI',
        version: response.data?.version,
        checked_at: new Date().toISOString(),
      };
    } catch {
      return {
        status: 'offline',
        mode: 'api',
        checked_at: new Date().toISOString(),
        message: 'Backend API is unreachable.',
      };
    }
  },

  async createScreening(
    file: File,
    onProgress?: (percent: number) => void,
  ): Promise<CreateScreeningResponse> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await httpClient.post<CreateScreeningResponse>('/api/v1/screenings', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      onUploadProgress: (event) => {
        if (onProgress && event.total && event.total > 0) {
          onProgress(Math.round((event.loaded * 100) / event.total));
        }
      },
    });

    return response.data;
  },

  async getScreeningById(screeningId: string): Promise<ScreeningRecord> {
    const response = await httpClient.get<ScreeningRecord>(
      `/api/v1/screenings/${encodeURIComponent(screeningId)}`,
    );
    return hydrateScreeningUrls(response.data);
  },

  async listScreenings(params: ScreeningQueryParams = {}): Promise<PaginatedScreeningsResponse> {
    const query: Record<string, string | number> = {
      page: params.page ?? 1,
      page_size: params.page_size ?? 10,
    };
    if (params.search && params.search.trim()) {
      query.search = params.search.trim();
    }
    if (params.grade !== undefined && params.grade !== 'all') {
      query.grade = params.grade;
    }
    if (params.status && params.status !== 'all') {
      query.status = params.status;
    }

    const response = await httpClient.get<PaginatedScreeningsResponse>('/api/v1/screenings', {
      params: query,
    });
    return {
      ...response.data,
      items: response.data.items.map((item) => ({
        ...item,
        thumbnail_url: resolveBackendAssetUrl(item.thumbnail_url),
      })),
    };
  },

  async getScreeningReport(screeningId: string): Promise<ScreeningReport> {
    const response = await httpClient.get<ScreeningReport>(
      `/api/v1/screenings/${encodeURIComponent(screeningId)}/report`,
    );
    return {
      ...response.data,
      original_image_url: resolveBackendAssetUrl(response.data.original_image_url),
      download_pdf_url: resolveBackendAssetUrl(response.data.download_pdf_url),
      grad_cam: response.data.grad_cam
        ? {
            ...response.data.grad_cam,
            heatmap_url: resolveBackendAssetUrl(response.data.grad_cam.heatmap_url),
            overlay_url: resolveBackendAssetUrl(response.data.grad_cam.overlay_url),
          }
        : null,
    };
  },

  async getGradCamForClass(screeningId: string, targetClass: DRGrade): Promise<GradCamResult> {
    const response = await httpClient.get<GradCamResult>(
      `/api/v1/screenings/${encodeURIComponent(screeningId)}/gradcam`,
      { params: { target_class: targetClass } },
    );
    return {
      ...response.data,
      heatmap_url: resolveBackendAssetUrl(response.data.heatmap_url),
      overlay_url: resolveBackendAssetUrl(response.data.overlay_url),
    };
  },
};
