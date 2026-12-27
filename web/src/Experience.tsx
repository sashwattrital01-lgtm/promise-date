import { useState } from "react";
import { fmt, type Context } from "./api";

export default function Experience({ run }: Context) {
  const [i, set] = useState(0);
  const routes = [...run.rows].sort(
    (a, b) => Number(b["Predicted Risk %"]) - Number(a["Predicted Risk %"]),
  );
  const row = routes[i];
  if (!row) return null;
  const top = Math.max(
    1,
    ...routes.flatMap((r) => [
      Number(r["Measured Late %"]),
      Number(r["Predicted Risk %"]),
    ]),
  );
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Carrier handoff</div>
          <h2>Where late orders concentrate</h2>
        </div>
        <small>Ordered by predicted risk</small>
      </div>
      <div className="tiers">
        {routes.map((r, k) => (
          <button
            className="tier"
            aria-pressed={i === k}
            key={k}
            onClick={() => set(k)}
          >
            <span>{String(r.Route).replace("->", " → ")}</span>
            <span className="meter">
              <i
                style={{
                  width: (Number(r["Predicted Risk %"]) / top) * 100 + "%",
                }}
              />
              <em
                style={{
                  left: (Number(r["Measured Late %"]) / top) * 100 + "%",
                }}
              />
            </span>
            <strong>{fmt(r["Predicted Risk %"])}%</strong>
          </button>
        ))}
      </div>
      <div className="inspect">
        {[
          "Route",
          "Orders",
          "Late Orders",
          "Measured Late %",
          "Avg Slack (d)",
        ].map((key) => (
          <div key={key}>
            <small>{key}</small>
            <b>{fmt(row[key]).replace("->", " → ")}</b>
          </div>
        ))}
      </div>
      <p className="hint">
        Bars show predicted risk. The marker shows the measured late rate.
        Choose a route to inspect the number of orders behind the rate.
      </p>
    </section>
  );
}
