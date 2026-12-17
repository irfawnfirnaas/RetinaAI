export const ACCEPTED_IMAGE_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png'] as const;
export const ACCEPTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png'] as const;
export const MAX_UPLOAD_SIZE_BYTES = 15 * 1024 * 1024; // 15 MB
export const MAX_UPLOAD_SIZE_LABEL = '15 MB';

export interface FileValidationResult {
  valid: boolean;
  error?: string;
}

export function validateFundusImageFile(file: File | null | undefined): FileValidationResult {
  if (!file) {
    return { valid: false, error: 'Please select a retinal fundus image file to upload.' };
  }

  const lowerName = file.name.toLowerCase();
  const hasValidExtension = ACCEPTED_IMAGE_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  const hasValidMime = ACCEPTED_IMAGE_MIME_TYPES.includes(
    file.type.toLowerCase() as (typeof ACCEPTED_IMAGE_MIME_TYPES)[number],
  );

  if (!hasValidExtension && !hasValidMime) {
    return {
      valid: false,
      error: 'Unsupported file format. Please upload a JPG, JPEG, or PNG retinal fundus image.',
    };
  }

  if (file.size === 0) {
    return {
      valid: false,
      error: 'The selected file is empty (0 bytes). Please choose a valid retinal image.',
    };
  }

  if (file.size > MAX_UPLOAD_SIZE_BYTES) {
    return {
      valid: false,
      error: `File size exceeds the ${MAX_UPLOAD_SIZE_LABEL} limit. Please compress or select a smaller image.`,
    };
  }

  return { valid: true };
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
