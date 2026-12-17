import { useEffect, useState } from 'react';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { z } from 'zod';
import { Send } from 'lucide-react';
import { useUploadScreening } from '@/hooks/useUploadScreening';
import { useScreeningPolling } from '@/hooks/useScreeningPolling';
import { isMockMode } from '@/services/screeningService';
import { validateFundusImageFile } from '@/utils/fileValidation';
import { PageHeader } from '@/components/layout/PageHeader';
import { Button } from '@/components/common/Button';
import { AlertBanner } from '@/components/common/AlertBanner';
import { Card } from '@/components/common/Card';
import { FundusDropzone } from '@/components/upload/FundusDropzone';
import { ImagePreviewCard } from '@/components/upload/ImagePreviewCard';
import { ImageRequirementsCard } from '@/components/upload/ImageRequirementsCard';
import { UploadProgressCard } from '@/components/upload/UploadProgressCard';

const uploadSchema = z.object({
  fundusFile: z
    .custom<File | null>((val) => val instanceof File, {
      message: 'Please select a retinal fundus image before submitting.',
    })
    .superRefine((file, ctx) => {
      const check = validateFundusImageFile(file);
      if (!check.valid) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: check.error ?? 'Invalid retinal fundus image file.',
        });
      }
    }),
});

type UploadFormValues = z.infer<typeof uploadSchema>;

export function NewScreeningPage() {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [submittedScreeningId, setSubmittedScreeningId] = useState<string | null>(null);

  const {
    setValue,
    watch,
    handleSubmit,
    setError,
    clearErrors,
    formState: { errors },
  } = useForm<UploadFormValues>({
    resolver: zodResolver(uploadSchema),
    defaultValues: {
      fundusFile: null as unknown as File,
    },
  });

  const selectedFile = watch('fundusFile') as File | null;

  const {
    mutateAsync: submitScreening,
    isPending: isUploading,
    uploadProgress,
    error: apiError,
    resetUpload,
  } = useUploadScreening();

  const { data: polledScreening } = useScreeningPolling(submittedScreeningId ?? undefined);

  // Revoke transient ObjectURL whenever previewUrl changes or unmounts
  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleFileSelected = (file: File) => {
    resetUpload();
    setSubmittedScreeningId(null);

    const validation = validateFundusImageFile(file);
    if (!validation.valid) {
      setError('fundusFile', {
        type: 'manual',
        message: validation.error ?? 'Invalid file.',
      });
      return;
    }

    clearErrors('fundusFile');
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    const nextUrl = URL.createObjectURL(file);
    setPreviewUrl(nextUrl);
    setValue('fundusFile', file, { shouldValidate: true });
  };

  const handleRemoveFile = () => {
    resetUpload();
    setSubmittedScreeningId(null);
    clearErrors('fundusFile');
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(null);
    setValue('fundusFile', null as unknown as File, { shouldValidate: false });
  };

  const onSubmit = async (values: UploadFormValues) => {
    if (!values.fundusFile) return;
    try {
      const response = await submitScreening(values.fundusFile);
      setSubmittedScreeningId(response.screening_id);
    } catch {
      // Normalized ApiError is surfaced via apiError
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="New Retinal Screening"
        description="Submit a retinal fundus photograph for automated diabetic retinopathy severity grading, lesion segmentation, and Grad-CAM explainability."
      />

      {isMockMode && (
        <AlertBanner tone="warning" title="Backend Inference Offline (Sample Data Mode)">
          You can test file validation, image preview, replacement, and removal here. However, submitting an image will not simulate fake AI predictions while <code>VITE_USE_MOCK_API=true</code>. Connect the FastAPI server to run real screening inference.
        </AlertBanner>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-5 lg:col-span-8">
          <form onSubmit={handleSubmit(onSubmit)} className="space-y-5" noValidate>
            {!selectedFile || !previewUrl ? (
              <FundusDropzone
                onFileSelected={handleFileSelected}
                disabled={isUploading}
                hasError={Boolean(errors.fundusFile)}
              />
            ) : (
              <ImagePreviewCard
                file={selectedFile}
                previewUrl={previewUrl}
                disabled={isUploading}
                onReplace={handleFileSelected}
                onRemove={handleRemoveFile}
              />
            )}

            {errors.fundusFile?.message && (
              <AlertBanner tone="error" title="File Validation Error">
                {errors.fundusFile.message}
              </AlertBanner>
            )}

            {apiError && (
              <AlertBanner tone="error" title="Submission Error">
                {apiError.message}
              </AlertBanner>
            )}

            <Card padding="sm" className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-xs text-ink-muted">
                Submit only de-identified retinal fundus photographs for research evaluation.
              </p>
              <Button
                type="submit"
                loading={isUploading}
                disabled={!selectedFile || isUploading}
                iconLeft={<Send className="h-4 w-4" />}
              >
                {isUploading ? 'Submitting…' : 'Submit for AI Screening'}
              </Button>
            </Card>
          </form>

          {(isUploading || submittedScreeningId) && (
            <UploadProgressCard
              uploadProgress={isUploading ? uploadProgress : 100}
              isUploading={isUploading}
              screeningId={submittedScreeningId}
              screeningStatus={polledScreening?.status ?? (submittedScreeningId ? 'queued' : null)}
              statusMessage={polledScreening?.status_message}
            />
          )}
        </div>

        <div className="lg:col-span-4">
          <ImageRequirementsCard />
        </div>
      </div>
    </div>
  );
}
