/**
 * Local sentence embeddings. all-MiniLM-L6-v2 through ONNX, 384 dimensions,
 * mean-pooled and L2 normalised so a dot product is the cosine similarity.
 *
 * Local on purpose: the whole corpus embeds in about a minute on a laptop, it
 * costs nothing per query, and the same input always produces the same vector,
 * which is what makes the evaluation numbers in eval.ts reproducible rather
 * than a snapshot of whatever a hosted model was doing that day.
 */
import { pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";

export const DIM = 384;
let fe: FeatureExtractionPipeline | null = null;

export async function embedder() {
  if (!fe) fe = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
  return fe;
}

export async function embed(texts: string[], batch = 32): Promise<Float32Array[]> {
  const f = await embedder();
  const out: Float32Array[] = [];
  for (let i = 0; i < texts.length; i += batch) {
    const slice = texts.slice(i, i + batch);
    const t = await f(slice, { pooling: "mean", normalize: true });
    const data = t.data as Float32Array;
    for (let j = 0; j < slice.length; j++) {
      out.push(new Float32Array(data.slice(j * DIM, (j + 1) * DIM)));
    }
  }
  return out;
}

export async function embedOne(text: string): Promise<Float32Array> {
  return (await embed([text]))[0];
}
