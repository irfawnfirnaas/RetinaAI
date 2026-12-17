import { USE_MOCK_API } from '@/services/api/httpClient';
import { screeningApi } from '@/services/api/screeningApi';
import { mockScreeningService } from '@/mocks/mockScreeningService';

/**
 * Unified screening service facade.
 * Switches cleanly between isolated mock development data and the FastAPI backend
 * via VITE_USE_MOCK_API without requiring changes in UI components.
 */
export const screeningService = USE_MOCK_API ? mockScreeningService : screeningApi;

export const isMockMode = USE_MOCK_API;
