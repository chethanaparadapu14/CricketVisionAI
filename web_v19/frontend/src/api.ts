import type {
  Analysis, Capabilities, Job
} from './types';

const API = '/api';

export async function request<T>(
  path: string,
  options?: RequestInit
): Promise<T> {

  const response = await fetch(
    `${API}${path}`,
    options
  );

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;

    try {
      const error = await response.json();

      if (error.detail) {
        detail = typeof error.detail === 'string'
          ? error.detail
          : JSON.stringify(error.detail);
      }
    } catch {
      // Preserve HTTP status for non-JSON errors.
    }

    throw new Error(detail);
  }

  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<{
    status: string;
    version?: string;
    results_available?: boolean;
  }>('/health'),

  capabilities: () =>
    request<Capabilities>('/jobs/capabilities'),

  saved: () =>
    request<Analysis>('/results'),

  upload: (file: File) =>
    request<Job>('/jobs', {
      method: 'POST',
      headers: {
        "X-CV-Filename": (typeof File !== "undefined" && file instanceof File ? encodeURIComponent(file.name) : ""),
        'Content-Type': 'video/mp4'
      },
      body: file
    }),

  job: (id: string) =>
    request<Job>(
      `/jobs/${encodeURIComponent(id)}`
    ),

  results: (id: string) =>
    request<Analysis>(
      `/jobs/${encodeURIComponent(id)}/results`
    ),

  video: (id?: string) =>
    id
      ? `/api/jobs/${encodeURIComponent(id)}/video`
      : '/api/video',

  export: (id?: string) =>
    id
      ? `/api/jobs/${encodeURIComponent(id)}/export`
      : '/api/export',

  context: (event: string, id?: string) =>
    id
      ? `/api/jobs/${encodeURIComponent(id)}/deliveries/${encodeURIComponent(event)}/context`
      : `/api/deliveries/${encodeURIComponent(event)}/context`
};
