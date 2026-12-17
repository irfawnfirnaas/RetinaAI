import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle } from 'lucide-react';
import { Button } from './Button';

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || 'An unexpected rendering error occurred.' };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('RetinaAI UI ErrorBoundary:', error.message, info.componentStack);
  }

  handleReset = () => {
    this.setState({ hasError: false, message: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-[320px] flex-col items-center justify-center rounded-card border border-red-200 bg-white p-8 text-center shadow-card">
          <AlertTriangle className="h-9 w-9 text-red-600" aria-hidden="true" />
          <h2 className="mt-3 text-lg font-semibold text-ink-primary">Interface Error</h2>
          <p className="mt-1 max-w-md text-sm text-ink-muted">{this.state.message}</p>
          <div className="mt-5 flex gap-3">
            <Button variant="outline" onClick={this.handleReset}>
              Try Again
            </Button>
            <Button onClick={() => window.location.assign('/dashboard')}>Return to Dashboard</Button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
