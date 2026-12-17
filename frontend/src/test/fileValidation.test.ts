import { describe, expect, it } from 'vitest';
import { MAX_UPLOAD_SIZE_BYTES, validateFundusImageFile } from '@/utils/fileValidation';

describe('validateFundusImageFile', () => {
  it('accepts valid PNG, JPG, and JPEG fundus images', () => {
    const png = new File(['png-bytes'], 'fundus.png', { type: 'image/png' });
    const jpg = new File(['jpg-bytes'], 'fundus.jpg', { type: 'image/jpeg' });
    const jpeg = new File(['jpeg-bytes'], 'fundus.jpeg', { type: 'image/jpeg' });

    expect(validateFundusImageFile(png)).toEqual({ valid: true });
    expect(validateFundusImageFile(jpg)).toEqual({ valid: true });
    expect(validateFundusImageFile(jpeg)).toEqual({ valid: true });
  });

  it('rejects unsupported file extensions and MIME types', () => {
    const pdf = new File(['%PDF-1.4'], 'scan.pdf', { type: 'application/pdf' });
    const result = validateFundusImageFile(pdf);
    expect(result.valid).toBe(false);
    expect(result.error).toMatch(/JPG, JPEG, or PNG/i);
  });

  it('rejects empty files', () => {
    const empty = new File([], 'empty.png', { type: 'image/png' });
    const result = validateFundusImageFile(empty);
    expect(result.valid).toBe(false);
    expect(result.error).toMatch(/empty/i);
  });

  it('rejects files exceeding 15 MB', () => {
    const oversized = new File(['x'], 'large.png', { type: 'image/png' });
    Object.defineProperty(oversized, 'size', { value: MAX_UPLOAD_SIZE_BYTES + 1 });

    const result = validateFundusImageFile(oversized);
    expect(result.valid).toBe(false);
    expect(result.error).toMatch(/15 MB/i);
  });
});
