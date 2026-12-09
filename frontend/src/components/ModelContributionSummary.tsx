"use client";

import { EegHeadMap } from "./EegHeadMap";
import { Icon } from "./Icon";
import {
  clock,
  nearbyMarkers,
  markerLabel,
  regionName,
  reviewPrompts,
  scoreChangeIfRemoved,
  splitByEffect,
  timeFocus,
  whatTheAiSaw,
  type PromptLevel,
} from "@/lib/eegExplanation";
import type { EegAnnotationEvent, ResearchAttribution } from "@/lib/types";

const SHOWN_PER_SIDE = 4;

/**
 * Clinician-facing explanation of one AI-flagged EEG event.
 *
 * Order follows how a reviewer works: what was flagged and how strongly,
 * where on the head, what to check, and when to look.
 */
export function ModelContributionSummary({
  attribution,
  index,
  total,
  markers,
  hasLinkedVideo,
  onSelectTime,
}: {
  attribution: ResearchAttribution;
  index: number;
  total: number;
  markers: EegAnnotationEvent[];
  hasLinkedVideo: boolean;
  onSelectTime: (seconds: number) => void;
}) {
  const split = splitByEffect(attribution);
  const focus = timeFocus(attribution);
  const prompts = reviewPrompts(attribution, split, focus, markers);
  const duration =
    attribution.windowEndSeconds - attribution.windowStartSeconds;
  const reviewAt = focus?.peakStart ?? attribution.windowStartSeconds;

  return (
    <article
      className="mt-4 overflow-hidden rounded-lg border border-rule bg-surface-soft"
      aria-label={`AI flag ${index + 1}`}
    >
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-4 py-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
            AI flag {index + 1}
            {total > 1 ? ` of ${total}` : ""}
          </p>
          <p className="text-lg font-semibold">
            {clock(attribution.windowStartSeconds)} –{" "}
            {clock(attribution.windowEndSeconds)}
            <span className="ml-2 text-sm font-normal text-ink-muted">
              ({Math.round(duration)} s)
            </span>
          </p>
        </div>
        <button
          type="button"
          className="rounded-md bg-teal px-4 py-2 text-sm font-semibold text-white hover:bg-teal-dark"
          onClick={() => onSelectTime(reviewAt)}
        >
          Review on EEG{hasLinkedVideo ? " & video" : ""} ▸
        </button>
      </header>

      <div className="grid gap-5 p-4 lg:grid-cols-[minmax(0,280px)_minmax(0,1fr)]">
        <div>
          <ScoreScale
            score={attribution.score}
            threshold={attribution.threshold}
          />
          <div className="mt-4">
            <EegHeadMap attribution={attribution} largest={split.largest} />
          </div>
        </div>

        <div className="min-w-0">
          <h3 className="text-sm font-semibold">What the AI reacted to</h3>
          <p className="mt-1 text-sm">{whatTheAiSaw(split, focus)}</p>

          <div className="mt-3 grid gap-4 sm:grid-cols-2">
            <EffectList
              title="Pushed towards an alert"
              tone="towards"
              channels={split.raised.slice(0, SHOWN_PER_SIDE)}
              largest={split.largest}
              empty="No electrode stood out."
            />
            <EffectList
              title="Pushed against an alert"
              tone="against"
              channels={split.heldDown.slice(0, SHOWN_PER_SIDE)}
              largest={split.largest}
              empty="No electrode stood out."
            />
          </div>

          {prompts.length ? (
            <>
              <h3 className="mt-5 text-sm font-semibold">Points to check</h3>
              <ul className="mt-2 grid gap-2">
                {prompts.map((prompt) => (
                  <li key={prompt.title}>
                    <PromptCard
                      level={prompt.level}
                      title={prompt.title}
                      detail={prompt.detail}
                      onSelect={
                        prompt.seconds === undefined
                          ? undefined
                          : () => onSelectTime(prompt.seconds as number)
                      }
                    />
                  </li>
                ))}
              </ul>
            </>
          ) : null}
        </div>
      </div>

      {focus ? (
        <EventTimeline
          attribution={attribution}
          focus={focus}
          markers={markers}
          onSelectTime={onSelectTime}
        />
      ) : null}

      <footer className="border-t border-rule px-4 py-3 text-xs text-ink-muted">
        <p>
          This shows what the AI reacted to so you can check its finding. It is
          not a diagnosis and does not show where a seizure starts.
          {hasLinkedVideo
            ? " Linked video jumps to the same moment when you review on the EEG."
            : ""}
        </p>
        <TechnicalDetails attribution={attribution} />
      </footer>
    </article>
  );
}

function ScoreScale({
  score,
  threshold,
}: {
  score: number;
  threshold: number;
}) {
  const pct = (value: number) => `${Math.min(100, Math.max(0, value * 100))}%`;
  return (
    <div>
      <div className="flex items-baseline justify-between text-sm">
        <span className="font-semibold">AI score</span>
        <span>
          <span className="text-lg font-semibold">{score.toFixed(2)}</span>
          <span className="text-ink-muted"> / 1.00</span>
        </span>
      </div>
      <div
        className="relative mt-2 h-3 rounded-full bg-black/10"
        role="img"
        aria-label={`AI score ${score.toFixed(2)}, alert level ${threshold.toFixed(2)}`}
      >
        <div
          className="absolute inset-y-0 left-0 rounded-full bg-amber"
          style={{ width: pct(score) }}
        />
        <div
          className="absolute -top-1 h-5 w-0.5 bg-ink"
          style={{ left: pct(threshold) }}
          aria-hidden="true"
        />
      </div>
      <p className="mt-1 text-xs text-ink-muted">
        Alert level {threshold.toFixed(2)} (black line). The score shows how
        strongly the AI reacted — it is not the chance of a seizure.
      </p>
    </div>
  );
}

function EffectList({
  title,
  tone,
  channels,
  largest,
  empty,
}: {
  title: string;
  tone: "towards" | "against";
  channels: ResearchAttribution["channelScores"];
  largest: number;
  empty: string;
}) {
  const towards = tone === "towards";
  return (
    <div>
      <h4
        className={`text-xs font-semibold uppercase tracking-wide ${towards ? "text-red" : "text-teal-dark"}`}
      >
        <span aria-hidden="true">{towards ? "▲ " : "▼ "}</span>
        {title}
      </h4>
      {channels.length ? (
        <ul className="mt-2 grid gap-1.5">
          {channels.map((channel) => {
            const size = Math.abs(scoreChangeIfRemoved(channel));
            return (
              <li key={channel.label} className="text-sm">
                <div className="flex items-baseline justify-between gap-2">
                  <span>
                    <span className="font-semibold">{channel.label}</span>{" "}
                    <span className="text-ink-muted">
                      {regionName(channel.label)}
                    </span>
                  </span>
                </div>
                <div className="mt-0.5 h-1.5 rounded bg-black/10">
                  <div
                    className={`h-1.5 rounded ${towards ? "bg-red" : "bg-teal"}`}
                    style={{ width: `${Math.max(5, (100 * size) / largest)}%` }}
                  />
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="mt-2 text-sm text-ink-muted">{empty}</p>
      )}
    </div>
  );
}

const PROMPT_STYLE: Record<
  PromptLevel,
  {
    box: string;
    icon: "alert" | "activity" | "info";
    tint: string;
    label: string;
  }
> = {
  caution: {
    box: "border-amber/40 bg-amber-soft",
    icon: "alert",
    tint: "text-amber",
    label: "Caution",
  },
  check: {
    box: "border-rule bg-surface",
    icon: "activity",
    tint: "text-teal-dark",
    label: "Check",
  },
  info: {
    box: "border-rule bg-surface",
    icon: "info",
    tint: "text-ink-muted",
    label: "Note",
  },
};

function PromptCard({
  level,
  title,
  detail,
  onSelect,
}: {
  level: PromptLevel;
  title: string;
  detail: string;
  onSelect?: () => void;
}) {
  const style = PROMPT_STYLE[level];
  return (
    <div
      className={`flex items-start gap-3 rounded-md border px-3 py-2 ${style.box}`}
    >
      <Icon
        name={style.icon}
        className={`mt-0.5 size-5 shrink-0 ${style.tint}`}
      />
      <div className="min-w-0 flex-1 text-sm">
        <p className="font-semibold">
          <span className="sr-only">{style.label}: </span>
          {title}
        </p>
        <p className="text-ink-muted">{detail}</p>
      </div>
      {onSelect ? (
        <button
          type="button"
          className="shrink-0 self-center text-sm font-semibold text-teal-dark underline"
          onClick={onSelect}
        >
          View
        </button>
      ) : null}
    </div>
  );
}

function EventTimeline({
  attribution,
  focus,
  markers,
  onSelectTime,
}: {
  attribution: ResearchAttribution;
  focus: NonNullable<ReturnType<typeof timeFocus>>;
  markers: EegAnnotationEvent[];
  onSelectTime: (seconds: number) => void;
}) {
  const span = Math.max(focus.contextEnd - focus.contextStart, 1e-6);
  const position = (seconds: number) =>
    `${Math.min(100, Math.max(0, (100 * (seconds - focus.contextStart)) / span))}%`;
  const flagLeft = position(attribution.windowStartSeconds);
  const flagWidth = `${Math.max(
    1,
    (100 * (attribution.windowEndSeconds - attribution.windowStartSeconds)) /
      span,
  )}%`;
  const visibleMarkers = nearbyMarkers(attribution, markers).filter(
    ({ event }) =>
      event.onsetSeconds >= focus.contextStart &&
      event.onsetSeconds <= focus.contextEnd,
  );

  return (
    <section
      className="border-t border-rule px-4 py-4"
      aria-label="When it mattered"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold">When it mattered</h3>
        <button
          type="button"
          className="text-sm text-teal-dark underline"
          onClick={() => onSelectTime(focus.peakStart)}
        >
          Most important moment: {clock(focus.peakStart)}–{clock(focus.peakEnd)}
        </button>
      </div>
      <div className="relative mt-3 h-14">
        <div
          className="absolute top-0 h-full rounded border-2 border-amber bg-amber-soft/60"
          style={{ left: flagLeft, width: flagWidth }}
          aria-hidden="true"
        />
        <div className="absolute inset-x-0 top-3 flex h-8 overflow-hidden rounded">
          {attribution.timeBins.map((bin, binIndex) => {
            const seconds = attribution.windowStartSeconds + bin.startSeconds;
            return (
              <button
                type="button"
                key={bin.startSeconds}
                className="h-full flex-1 bg-teal"
                style={{ opacity: 0.1 + 0.85 * focus.intensities[binIndex] }}
                aria-label={`View EEG at ${clock(seconds)}`}
                title={clock(seconds)}
                onClick={() => onSelectTime(seconds)}
              />
            );
          })}
        </div>
        {visibleMarkers.map(({ event }) => (
          <div
            key={`${event.kind}-${event.onsetSeconds}`}
            className={`absolute top-0 h-full w-0.5 ${event.kind === "seizure_event" ? "bg-red" : "bg-ink-muted"}`}
            style={{ left: position(event.onsetSeconds) }}
            title={`${markerLabel(event)} at ${clock(event.onsetSeconds)}`}
          />
        ))}
      </div>
      <div className="mt-1 flex justify-between text-xs text-ink-muted">
        <span>{clock(focus.contextStart)}</span>
        <span>{clock(focus.contextEnd)}</span>
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-muted">
        <li className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-5 rounded-sm border-2 border-amber bg-amber-soft"
            aria-hidden="true"
          />
          AI flag
        </li>
        <li className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-5 rounded-sm bg-teal"
            aria-hidden="true"
          />
          Darker = AI paid more attention
        </li>
        {visibleMarkers.length ? (
          <li className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-3 w-0.5 bg-ink-muted"
              aria-hidden="true"
            />
            Recording marker
          </li>
        ) : null}
        <li>Click anywhere on the strip to view that moment.</li>
      </ul>
    </section>
  );
}

function TechnicalDetails({
  attribution,
}: {
  attribution: ResearchAttribution;
}) {
  const totalInfluence =
    attribution.channelScores.reduce(
      (sum, channel) => sum + channel.meanAbsoluteAttribution,
      0,
    ) || 1;
  return (
    <details className="mt-2">
      <summary className="cursor-pointer">Technical details</summary>
      <p className="mt-2">
        Method: Integrated Gradients (share of attention per electrode) with an
        electrode-removal check (change in AI score when the electrode is
        removed). Attention shows how strongly the AI responded to an electrode
        in either direction; the removal check shows the direction. Peak score{" "}
        {attribution.score.toFixed(3)}, alert level{" "}
        {attribution.threshold.toFixed(2)}. Uncalibrated research output.
      </p>
      <table className="mt-2 w-full max-w-lg text-left">
        <thead>
          <tr>
            <th className="py-1 font-semibold">Electrode</th>
            <th className="py-1 font-semibold">Region</th>
            <th className="py-1 font-semibold">Share of attention</th>
            <th className="py-1 font-semibold">Score change if removed</th>
          </tr>
        </thead>
        <tbody>
          {[...attribution.channelScores]
            .sort(
              (a, b) => b.meanAbsoluteAttribution - a.meanAbsoluteAttribution,
            )
            .map((channel) => {
              const change = scoreChangeIfRemoved(channel);
              return (
                <tr key={channel.label} className="border-t border-rule">
                  <td className="py-1">{channel.label}</td>
                  <td className="py-1">{regionName(channel.label)}</td>
                  <td className="py-1">
                    {(
                      (100 * channel.meanAbsoluteAttribution) /
                      totalInfluence
                    ).toFixed(1)}
                    %
                  </td>
                  <td className="py-1">
                    {channel.occlusionScoreDrop === undefined
                      ? "–"
                      : `${change >= 0 ? "+" : "−"}${Math.abs(change).toFixed(3)}`}
                  </td>
                </tr>
              );
            })}
        </tbody>
      </table>
    </details>
  );
}
