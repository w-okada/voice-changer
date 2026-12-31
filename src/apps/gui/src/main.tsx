import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { initExternalLinks } from "./external";
import { connect, initDocument } from "./store";
import "./styles/tokens.css";
import "./styles/controls.css";
import "./styles/desk.css";
import "./styles/sheets.css";

initDocument();
initExternalLinks();
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
void connect();
