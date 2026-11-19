// Optional browser acceptance: npm install --no-save --package-lock=false playwright@1.62.1
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const child = spawn(process.env.PYTHON || 'python', ['live-web/serve.py', '--mode', 'mock', '--port', '0'], {cwd:root});
let browser;
(async () => {
    const base = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Mock server startup timed out')), 10000);
        let text = '';
        child.stdout.on('data', chunk => {
            text += chunk;
            const match = text.match(/http:\/\/127\.0\.0\.1:\d+/);
            if (match) {clearTimeout(timer);resolve(match[0]);}
        });
        child.on('error', reject);
        child.on('exit', code => {clearTimeout(timer);reject(new Error(`Server exited ${code}`));});
    });
    browser = await chromium.launch({headless:true, ...(process.env.BROWSER_CHANNEL ? {channel:process.env.BROWSER_CHANNEL} : {})});
    const page = await browser.newPage({viewport:{width:1440,height:1000}});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('dialog', dialog => dialog.accept());
    await page.goto(base);
    await page.waitForFunction(() => document.querySelector('#mode-badge').textContent.includes('模拟开发模式'));
    async function scenario(value, status) {
        await page.selectOption('#mock-scenario', value);
        await page.click('#apply-scenario');
        await page.waitForFunction(status => document.querySelector('#live-status').textContent.includes(status), status);
    }
    await page.selectOption('#preview-mode', 'full');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.locator('#live-image').waitFor({state:'visible'});
    await page.waitForFunction(() => /网页更新：[\d.]+ 帧/.test(document.querySelector('#display-rate').textContent));
    assert.ok((await page.locator('#abnormal-text').textContent()).includes('头部前倾'));
    assert.equal(await page.locator('#delete-result').isDisabled(), true);
    await page.click('#pause-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '已暂停');
    assert.equal(await page.locator('#display-rate').textContent(), '网页更新：—');
    await page.click('#pause-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.click('#stop-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('已停止'));
    await page.selectOption('#preview-mode', 'pose');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    assert.equal(await page.locator('#driver-age').textContent(), '未启用');
    await page.click('#stop-live');
    await page.selectOption('#preview-mode', 'full');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    assert.notEqual(await page.locator('#driver-age').textContent(), '未启用');
    await page.click('#stop-live');
    await scenario('busy', '设备被占用');
    assert.equal(await page.locator('#start-live').isDisabled(), true);
    assert.ok((await page.locator('#occupancy').textContent()).includes('小李'));
    assert.equal(await page.locator('#live-image').isHidden(), true);
    for (const [name, count] of [['multiple', 3], ['empty', 0], ['occluded', 1], ['danger', 1]]) {
        await scenario(name, '正在推理');
        await page.waitForFunction(([name, count]) =>
            document.querySelector('#live-image').src.endsWith('/fixtures/detection.svg#' + name) &&
            document.querySelector('#live-targets').textContent === String(count), [name, count]);
    }
    await scenario('error', '模拟异常');
    await scenario('completed', '检测完成');
    await page.locator('#live-image').waitFor({state:'visible'});
    await page.click('#delete-result');
    await page.waitForFunction(() => document.querySelector('#action-message').textContent.includes('已删除'));
    assert.equal(await page.locator('#live-image').getAttribute('src'), null);
    assert.equal(await page.locator('#display-rate').textContent(), '网页更新：—');
    await page.reload();
    await page.waitForFunction(() => document.querySelector('#mode-badge').textContent.includes('模拟开发模式'));
    assert.equal(await page.locator('#live-image').getAttribute('src'), null);
    await scenario('running', '正在推理');
    await page.locator('#live-image').waitFor({state:'visible'});
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth+2), false, 'mobile overflow');
    assert.deepEqual(errors, []);
    console.log('PASS: browser scenarios, start/pause/resume/stop, mock warning, occupancy, delete/reload, narrow screen');
})().catch(error => {console.error(error);process.exitCode=1;}).finally(async () => {
    await browser?.close();
    child.kill();
});
