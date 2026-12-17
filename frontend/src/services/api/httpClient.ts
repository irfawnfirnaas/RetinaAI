import axios, { AxiosError } from 'axios';
import type { ApiError } from '@/types/api';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
).replace(/\/+$/, '');

export const USE_MOCK_API =
  String(import.meta.env.VITE_USE_MOCK_API ?? 'true').toLowerCase() === 'true';

export const httpClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30_000,
  headers: {
    Accept: 'application/json',
  },
});

export function normalizeApiError(error: unknown): ApiError {
  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<{ detail?: string; message?: string; code?: string }>;
    if (axiosErr.code === 'ECONNABORTED') {
      return {
        status: 408,
        code: 'TIMEOUT',
        message: 'The request timed out while communicating with the RetinaAI backend.',
      };
    }
    if (!axiosErr.response) {
      return {
        status: 0,
        code: 'NETWORK_ERROR',
        message:
          'Unable to reach the RetinaAI backend server. Verify the FastAPI server is running and CORS/base URL are configured.',
      };
    }

    const { status, data } = axiosErr.response;
    const serverMessage =
      (typeof data?.detail === 'string' && data.detail) ||
      (typeof data?.message === 'string' && data.message) ||
      axiosErr.message;

    return {
      status,
      code: data?.code || `HTTP_${status}`,
      message: serverMessage || 'An unexpected server error occurred.',
    };
  }

  if (error instanceof Error) {
    return {
      status: 500,
      code: 'CLIENT_ERROR',
      message: error.message,
    };
  }

  return {
    status: 500,
    code: 'UNKNOWN_ERROR',
    message: 'An unknown error occurred.',
  };
}

httpClient.interceptors.response.use(
  (response) => response,
  (error) => Promise.reject(normalizeApiError(error)),
);
