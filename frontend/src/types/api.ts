import type { DRGrade, ProcessingStatus, ScreeningListItem } from './screening';

export interface ApiError {
  status: number;
  code: string;
  message: string;
  details?: string;
}

export interface ScreeningQueryParams {
  page?: number;
  page_size?: number;
  search?: string;
  grade?: DRGrade | 'all';
  status?: ProcessingStatus | 'all';
}

export interface PaginatedScreeningsResponse {
  items: ScreeningListItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  grade_distribution: Record<DRGrade, number>;
  status_counts: Record<ProcessingStatus, number>;
}

export interface CreateScreeningResponse {
  screening_id: string;
  status: ProcessingStatus;
  message?: string;
}
