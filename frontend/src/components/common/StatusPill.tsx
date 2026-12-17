import { AlertCircle, CheckCircle2, Clock, Loader2 } from 'lucide-react';
import type { ImageQualityStatus, ProcessingStatus } from '@/types/screening';
import { IMAGE_QUALITY_LABELS, PROCESSING_STATUS_LABELS } from '@/utils/drMetadata';
import { Badge, type BadgeTone } from './Badge';

export function ProcessingStatusPill({ status }: { status: ProcessingStatus }) {
  const config: Record<ProcessingStatus, { tone: BadgeTone; icon: typeof Clock; spin?: boolean }> = {
    queued: { tone: 'neutral', icon: Clock },
    processing: { tone: 'info', icon: Loader2, spin: true },
    completed: { tone: 'success', icon: CheckCircle2 },
    failed: { tone: 'critical', icon: AlertCircle },
  };
  const { tone, icon: Icon, spin } = config[status];
  return (
    <Badge tone={tone}>
      <Icon className={`h-3.5 w-3.5 ${spin ? 'animate-spin' : ''}`} aria-hidden="true" />
      <span>{PROCESSING_STATUS_LABELS[status]}</span>
    </Badge>
  );
}

export function ImageQualityPill({ quality }: { quality: ImageQualityStatus }) {
  const toneMap: Record<ImageQualityStatus, BadgeTone> = {
    acceptable: 'teal',
    borderline: 'warning',
    ungradable: 'critical',
    unavailable: 'neutral',
  };
  return <Badge tone={toneMap[quality]}>{IMAGE_QUALITY_LABELS[quality]}</Badge>;
}
