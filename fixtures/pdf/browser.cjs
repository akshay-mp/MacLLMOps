const fs = require('node:fs');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const [base, fixture, output] = process.argv.slice(2);
const evidence = { status: 'failed', checks: {} };
const requireCheck = (ok, message) => {
  if (!ok) throw new Error(message);
};

async function verify() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  try {
    const context = await browser.newContext();
    await context.route('**/*', route => {
      const url = new URL(route.request().url());
      return url.origin === base || ['blob:', 'data:'].includes(url.protocol)
        ? route.continue() : route.abort();
    });
    const page = await context.newPage();
    const scriptErrors = [];
    page.on('pageerror', error => scriptErrors.push(error.message));
    await page.goto(base, { waitUntil: 'domcontentloaded', timeout: 12000 });
    const input = page.locator('input[type=file]').first();
    await input.waitFor({ state: 'attached', timeout: 6000 });
    const uploadResponse = page.waitForResponse(response =>
      response.url() === base + '/api/documents' && response.request().method() === 'POST', { timeout: 16000 });
    const uploadInteraction = async () => {
      await input.setInputFiles(fixture);
      const upload = page.getByRole('button', { name: /upload|parse pdf|index pdf/i }).first();
      if (await upload.count() && await upload.isEnabled()) await upload.click({ timeout: 5000 });
    };
    const [uploaded] = await Promise.all([uploadResponse, uploadInteraction()]);
    const document = await uploaded.json();
    requireCheck([201, 202].includes(uploaded.status()) && document.document_id, 'browser upload failed');
    await page.getByText(/\b(ready|indexed)\b/i).first().waitFor({ state: 'visible', timeout: 12000 });
    evidence.checks.upload_ready = true;

    const question = page.getByRole('textbox').first();
    const send = page.getByRole('button', { name: /ask|send/i }).first();
    async function ask(text) {
      await question.fill(text, { timeout: 7000 });
      const [response] = await Promise.all([
        page.waitForResponse(candidate => candidate.url() === base + '/api/chat'
          && candidate.request().method() === 'POST', { timeout: 43000 }),
        send.click({ timeout: 6000 }),
      ]);
      requireCheck(response.status() === 200, 'browser chat failed');
      const payload = response.request().postDataJSON();
      return { answer: await response.json(), payload };
    }
    const first = await ask('In Table 3-1 on physical page 4, what was the measured pressure for PT-305?');
    requireCheck(/5,?788/.test(first.answer.answer)
      && first.answer.citations?.some(source => source.page === 4), 'incorrect table answer or citation');
    await page.getByText(/5,?788/).first().waitFor({ state: 'visible', timeout: 5000 });
    evidence.checks.table_answer = first.answer.answer;

    const second = await ask('What was its deviation in kPa?');
    requireCheck(second.payload.conversation_id === first.answer.conversation_id
      && second.payload.document_id === first.payload.document_id, 'browser lost conversation scope');
    requireCheck(/[-−]\s*12\b/.test(second.answer.answer)
      && second.answer.citations?.some(source => source.page === 4), 'incorrect contextual follow-up');
    evidence.checks.follow_up = second.answer.answer;
    const citationPath = '/api/documents/' + document.document_id + '/pages/4';
    const link = page.locator('a').filter({ hasText: /page\s*4|p\.?\s*4/i }).first();
    await link.waitFor({ state: 'visible', timeout: 6000 });
    const linkURL = new URL(await link.getAttribute('href'), base);
    requireCheck(linkURL.origin === base && linkURL.pathname === citationPath, 'wrong citation target');
    const [preview] = await Promise.all([
      context.waitForEvent('response', { predicate: response => response.url() === linkURL.href, timeout: 12000 }),
      link.click({ timeout: 5000 }),
    ]);
    requireCheck(preview.status() === 200 && /^(application\/pdf|image\/(png|jpeg))\b/.test(
      preview.headers()['content-type'] || ''), 'citation preview failed');
    evidence.checks.citation_opened = citationPath;
    requireCheck(scriptErrors.length === 0, 'UI script errors: ' + scriptErrors.join(', '));
    evidence.status = 'passed';
  } finally {
    await browser.close();
  }
}

verify().catch(error => { evidence.error = error.message; process.exitCode = 1; })
  .finally(() => fs.writeFileSync(output, JSON.stringify(evidence, null, 2) + '\n'));
