import { useQuery } from '@tanstack/react-query';
import { screeningService } from '@/services/screeningService';

export function useScreeningReport(screeningId: string | undefined) {
  return useQuery({
    queryKey: ['screening-report', screeningId],
    queryFn: () => {
      if (!screeningId) {
        throw new Error('Missing screening identifier.');
      }
      return screeningService.getScreeningReport(screeningId);
    },
    enabled: Boolean(screeningId),
  });
}
