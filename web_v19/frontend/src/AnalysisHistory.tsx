
import { useEffect, useState } from "react";

type HistoryItem = {
  job_id: string;
  filename: string;
  created_at: number;
  upload_bytes: number;
  status: string;
  current_stage?: string;
  results_available: boolean;
};

export default function AnalysisHistory() {

  const [items, setItems] = useState<HistoryItem[]>([]);
  const [error, setError] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [expanded, setExpanded] = useState(true);

  async function refresh() {
    try {
      const response = await fetch("/api/history", {
        cache: "no-store",
        credentials: "same-origin"
      });

      if (!response.ok) {
        throw new Error("History is temporarily unavailable.");
      }

      const result = await response.json();

      setItems(result.analyses ?? []);
      setError("");
      setLoaded(true);

    } catch (err) {
      setError(String(err));
    }
  }

  useEffect(() => {
    void refresh();

    const timer = window.setInterval(
      () => void refresh(), 10000
    );

    return () => window.clearInterval(timer);
  }, []);

  async function remove(item: HistoryItem) {

    if (!window.confirm(
      "Remove this analysis from your browser history? " +
      "You will no longer be able to reopen it."
    )) return;

    try {
      const response = await fetch(
        "/api/history/" + item.job_id + "/remove",
        { method: "POST" }
      );

      if (!response.ok) {
        throw new Error("Unable to remove analysis.");
      }

      await refresh();

    } catch (err) {
      setError(String(err));
    }
  }

  return (
    <section id="analysis-history"
      style={{
        border: "1px solid #285c49",
        background: "#10251d",
        borderRadius: 14,
        padding: 18,
        marginBottom: 18,
        color: "#e5f7ed"
      }}>

      <div style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 12,
        flexWrap: "wrap"
      }}>
        <div>
          <h2 style={{ margin: "0 0 5px" }}>
            Analysis History
          </h2>

          <small style={{ color: "#9db8a9" }}>
            Your previous uploads in this browser
          </small>
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <button onClick={() => void refresh()}>
            Refresh
          </button>

          <button onClick={() => setExpanded(!expanded)}>
            {expanded ? "Hide" : "Show"}
          </button>
        </div>
      </div>

      {error && <p role="alert">{error}</p>}

      {expanded && (
        <div style={{
          display: "grid",
          gap: 10,
          marginTop: 15
        }}>

          {!items.length && (
            <p style={{ color: "#9db8a9" }}>
              {loaded
                ? "No previous uploads yet. Upload a cricket video to begin."
                : "Loading your analysis history..."}
            </p>
          )}

          {items.map(item => (
            <div key={item.job_id} style={{
              padding: 12,
              border: "1px solid #285c49",
              borderRadius: 9,
              display: "flex",
              alignItems: "center",
              gap: 12,
              flexWrap: "wrap"
            }}>
              <div style={{
                flex: 1,
                minWidth: 180,
                overflowWrap: "anywhere"
              }}>

                <strong>{item.filename}</strong>

                <div style={{
                  fontSize: 12,
                  color: "#9db8a9",
                  marginTop: 5
                }}>
                  {item.created_at > 0
                    ? new Date(
                        item.created_at * 1000
                      ).toLocaleString()
                    : "Earlier analysis"}

                  {" · "}

                  {(item.upload_bytes / 1048576).toFixed(2)}
                  {" MiB"}
                </div>

                <div style={{
                  color: item.status === "completed"
                    ? "#44d8a2" : "#d7cda4",
                  marginTop: 4,
                  fontSize: 13
                }}>
                  {item.status === "completed"
                    ? "Analysis completed"
                    : item.current_stage || item.status}
                </div>
              </div>

              <button
                disabled={!item.results_available}
                onClick={() => {
                  window.location.assign(
                    "/?job=" + item.job_id
                  );
                }}>
                Open analysis
              </button>

              <button
                disabled={[
                  "uploading", "queued", "running"
                ].includes(item.status)}
                onClick={() => void remove(item)}>
                Remove
              </button>

            </div>
          ))}
        </div>
      )}

      <small style={{
        display: "block",
        color: "#9db8a9",
        marginTop: 12
      }}>
        History is private to this browser session.
        Removing an entry revokes access; it does not
        immediately erase stored processing files.
      </small>
    </section>
  );
}
