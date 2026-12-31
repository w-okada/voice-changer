import { Dialog } from "../components/Dialog";
import { Bars, Icon } from "../components/Icon";
import { links } from "../links";
import { useT } from "../store";

/** 起動したときに出す案内: できることの紹介と、支援のお願い。 */
export function WelcomeDialog(props: { onClose: () => void }) {
  const t = useT();
  const support = links.find((l) => l.label === "support" && l.url);
  return (
    <Dialog
      title={t("welcomeTitle")}
      onClose={props.onClose}
      footer={
        <button className="primary push" onClick={props.onClose} data-testid="welcome-start">
          {t("welcomeStart")}
        </button>
      }
    >
      <div className="welcome" data-testid="welcome">
        <Bars />
        <p className="lead">{t("welcomeIntro")}</p>
      </div>
      <h3>{t("welcomeFeaturesTitle")}</h3>
      <ul className="checks">
        {(["welcomeFeature1", "welcomeFeature2", "welcomeFeature3"] as const).map((key) => (
          <li key={key}>
            <Icon name="check" />
            {t(key)}
          </li>
        ))}
      </ul>
      {support ? (
        <>
          <h3>{t("welcomeSupportTitle")}</h3>
          <p>
            {t("welcomeSupportText")}{" "}
            <a href={support.url} target="_blank" rel="noopener noreferrer">
              {t("welcomeSupportLink")}
            </a>
          </p>
        </>
      ) : null}
    </Dialog>
  );
}
