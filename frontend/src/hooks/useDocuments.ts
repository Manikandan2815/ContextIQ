import { useCallback, useEffect, useState } from 'react';
import {
  getDocuments,
  ingestDocument,
  type DocumentInfo,
  type IngestResponse,
} from '../api/client';

/**
 * Shared document list and upload helpers for the Chat sidebar and Documents
 * page. Data lives in memory; refresh() re-fetches the backend list.
 */
export function useDocuments() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async (showLoading = true) => {
    if (showLoading) {
      setLoading(true);
    }
    try {
      const data = await getDocuments();
      setDocuments(data.documents);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load documents.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    getDocuments()
      .then((data) => {
        if (active) {
          setDocuments(data.documents);
          setError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : 'Could not load documents.');
        }
      })
      .finally(() => {
        if (active) {
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const upload = useCallback(
    async (file: File): Promise<IngestResponse> => {
      const result = await ingestDocument(file);
      await refresh(false);
      return result;
    },
    [refresh],
  );

  return { documents, loading, error, refresh, upload };
}
