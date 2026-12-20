import { Dialog } from "../components/Dialog";
import { links } from "../links";
import { useT } from "../store";

/** 起動したときに出す案内: できることの紹介と、支援のお願い。 */
export function WelcomeDialog(props: { onClose: () => void }) {
  const t = useT();
  const support = links.find((l) => l.label === "support" && l.url);
  return (
    <Dialog title={t("welcomeTitle")} onClose={props.onClose}>
      <section className="stack" data-testid="welcome">
        <p>{t("welcomeIntro")}</p>
        <h3>{t("welcomeFeaturesTitle")}</h3>
        <ul className="welcome-list">
          <li>{t("welcomeFeature1")}</li>
          <li>{t("welcomeFeature2")}</li>
          <li>{t("welcomeFeature3")}</li>
        </ul>
      </section>
      {support ? (
        <section className="stack">
          <h3>{t("welcomeSupportTitle")}</h3>
          <p>{t("welcomeSupportText")}</p>
          <p>
            <a className="welcome-support" href={support.url} target="_blank" rel="noopener noreferrer">
              {t("welcomeSupportLink")}
            </a>
          </p>
        </section>
      ) : null}
      <div className="row welcome-start">
        <button className="primary" onClick={props.onClose} data-testid="welcome-start">
          {t("welcomeStart")}
        </button>
      </div>
    </Dialog>
  );
}
