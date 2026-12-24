// Confere se o navegador chega às mesmas respostas do Python.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Forest, Recognizer, readExamples, resample, tabular } from "../../web/libras.mjs";

const file = (name) => readFileSync(new URL(`../../web/${name}`, import.meta.url));
const bytes = (name) => Uint8Array.from(file(name)).buffer;
const info = JSON.parse(file("modelo.json"));
const forest = new Forest(bytes("modelo.bin"), info.trees, info.classes);
const examples = readExamples(bytes("exemplos.bin"), info);

test("mesmas probabilidades do scikit-learn", () => {
  info.classes.forEach((sign, i) => {
    const probs = forest.predict(tabular(examples[sign]));
    // Um atributo pode cair do outro lado de um corte por arredondamento: até 2 árvores.
    probs.forEach((p, k) => assert.ok(Math.abs(p - info.expected[i][k]) <= 2.01 / info.trees.length));
    assert.equal(forest.best(examples[sign]).sign, sign);
  });
});

test("cada sinal tem um áudio", () => {
  for (const name of ["silencio", ...info.classes]) assert.ok(file(`voz/${name}.mp3`).length > 1000);
});

test("reamostragem mantém o primeiro e o último quadro", () => {
  for (const n of [1, 30, 60, 200]) {
    const out = resample(Array.from({ length: n }, (_, i) => i));
    assert.deepEqual([out.length, out[0], out.at(-1)], [60, 0, n - 1]);
  }
});

const hand = new Float32Array(150).fill(0.5);
const noHand = hand.map((v, i) => (i < 66 ? v : 0));
const run = (recognizer, seconds, handUntil) => {
  const found = [];
  for (let i = 0; i < seconds * 30; i++) {
    const t = i / 30;
    if (recognizer.update(t < handUntil ? hand : noHand, t)) found.push(t);
  }
  return found;
};
const sure = (confidence) => () => ({ sign: "casa", confidence });

test("reconhecedor segue as mesmas regras", () => {
  assert.equal(run(new Recognizer(sure(0.9), 0.4), 15, 5.5).length, 1);
  assert.equal(run(new Recognizer(sure(0.9), 0.4), 12, 99).length, 2);
  assert.equal(run(new Recognizer(sure(0.3), 0.4), 12, 99).length, 0);
  assert.equal(run(new Recognizer(sure(0.9), 0.4), 12, 0).length, 0);
});
