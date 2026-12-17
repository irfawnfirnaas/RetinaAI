import { useQuery } from '@tanstack/react-query';
import type { ScreeningQueryParams } from '@/types/api';
import { screeningService } from '@/services/screeningService';

export function useScreeningsList(params: ScreeningQueryParams = {}) {
  return useQuery({
    queryKey: ['screenings', params],
    queryFn: () => screeningService.listScreenings(params),
    staleTime: 15_000,
  });
}
