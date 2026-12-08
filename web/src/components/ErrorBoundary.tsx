import { Component, type ReactNode } from "react";
import { TriangleAlert } from "lucide-react";

/** Keeps one broken page from blanking the whole dashboard. Reset by changing `resetKey` (the route). */
export class ErrorBoundary extends Component<{ children: ReactNode; resetKey: string }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidUpdate(prev: { resetKey: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="card card-pad mx-auto mt-10 max-w-xl text-center">
        <TriangleAlert className="mx-auto h-8 w-8 text-watch" />
        <h2 className="mt-3 text-lg font-semibold text-ink-100">This page hit an error</h2>
        <p className="mono mt-2 break-words text-ink-400">{this.state.error.message}</p>
        <button className="btn-ghost mx-auto mt-4" onClick={() => this.setState({ error: null })}>Try again</button>
      </div>
    );
  }
}
