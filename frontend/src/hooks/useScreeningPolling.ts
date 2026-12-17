import { useQuery } from '@tanstack/react-query';
import { screeningService } from '@/services/screeningService';

export function useScreeningPolling(screeningId: string | undefined) {
  return useQuery({
    queryKey: ['screening', screeningId],
    queryFn: () => {
      if (!screeningId) {
        throw new Error('Missing screening identifier.');
      }
      return screeningService.getScreeningById(screeningId);
    },
    enabled: Boolean(screeningId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      if (status === 'queued' || status === 'processing') {
        return 2500;
      }
      return false;
    },
  });
}
