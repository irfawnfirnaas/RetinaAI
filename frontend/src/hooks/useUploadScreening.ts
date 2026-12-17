import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { screeningService } from '@/services/screeningService';
import type { ApiError } from '@/types/api';

export function useUploadScreening() {
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const queryClient = useQueryClient();

  const mutation = useMutation({
    mutationFn: (file: File) => {
      setUploadProgress(0);
      return screeningService.createScreening(file, (percent) => {
        setUploadProgress(percent);
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['screenings'] });
    },
  });

  const resetUpload = () => {
    setUploadProgress(0);
    mutation.reset();
  };

  return {
    ...mutation,
    uploadProgress,
    error: mutation.error as ApiError | null,
    resetUpload,
  };
}
