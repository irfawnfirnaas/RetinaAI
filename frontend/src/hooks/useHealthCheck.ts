import { useQuery } from '@tanstack/react-query';
import { screeningService } from '@/services/screeningService';

export function useHealthCheck() {
  return useQuery({
    queryKey: ['health'],
    queryFn: () => screeningService.checkHealth(),
    staleTime: 30_000,
    refetchInterval: 60_000,
    retry: false,
  });
}
