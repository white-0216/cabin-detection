// Optional browser acceptance: npm install --no-save --package-lock=false playwright@1.62.1
const {chromium} = require('playwright');
const {spawn} = require('node:child_process');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const root = path.resolve(__dirname, '..');
const screenshotDir = process.env.SCREENSHOT_DIR ? path.resolve(process.env.SCREENSHOT_DIR) : null;
if (screenshotDir) fs.mkdirSync(screenshotDir, {recursive:true});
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
    async function screenshot(name) {
        if (screenshotDir) await page.screenshot({path:path.join(screenshotDir, name), fullPage:true});
    }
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
    assert.ok(await page.locator('#event-list li').count() > 0);
    await screenshot('01-full-running.png');
    assert.equal(await page.locator('#delete-result').isDisabled(), true);
    await page.click('#pause-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '已暂停');
    assert.equal(await page.locator('#display-rate').textContent(), '网页更新：—');
    assert.ok((await page.locator('#live-freshness').textContent()).includes('结果定格'));
    await screenshot('02-paused.png');
    await page.click('#pause-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.evaluate(() => fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'pause'})}));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '已暂停' && document.querySelector('#live-freshness').textContent.includes('结果定格'));
    await page.evaluate(() => fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'resume'})}));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理' && document.querySelector('#live-freshness').textContent.includes('持续更新'));
    await page.click('#stop-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('已停止'));
    assert.ok((await page.locator('#live-freshness').textContent()).includes('最后一帧'));
    await screenshot('03-stopped.png');
    await page.selectOption('#preview-mode', 'pose');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    assert.equal(await page.locator('#driver-age').textContent(), '未启用');
    await page.click('#stop-live');
    await page.selectOption('#preview-mode', 'full');
    await page.click('#start-live');
    await page.waitForFunction(() => document.querySelector('#live-status').textContent === '正在推理');
    await page.waitForFunction(() => document.querySelector('#driver-age').textContent === '18-100');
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
        const eventDiagnosis = await page.evaluate(() => ({scenario:snapshot?.frame?.scenario, events:snapshot?.frame?.events, history:eventHistory.length, html:document.querySelector('#event-list').innerHTML}));
        assert.ok(await page.locator('#event-list li').count() > 0, `${name}: ${JSON.stringify(eventDiagnosis)}`);
        assert.equal(await page.locator('#live-fps').textContent(), '模拟');
        if (name === 'multiple') assert.equal(await page.locator('#summary-driver .summary-state').textContent(), '有人');
        if (name === 'empty') {
            assert.equal(await page.locator('#driver-status-badge').textContent(), '无人');
            assert.equal(await page.locator('#codriver-status-badge').textContent(), '无人');
        }
        if (name === 'occluded') {
            const diagnosis = await page.evaluate(() => ({profile:snapshot?.profile, reading:snapshot?.frame?.observations?.['codriver.age'], raw:snapshot?.frame?.ui_state?.codriver_age}));
            assert.equal(await page.locator('#codriver-age').textContent(), '待复核', JSON.stringify(diagnosis));
            assert.ok((await page.locator('#abnormal-text').textContent()).includes('判断依据不足'));
            assert.ok((await page.locator('#abnormal-bar').getAttribute('class')).includes('review'));
        }
        if (name === 'danger') {
            assert.ok((await page.locator('#abnormal-text').textContent()).includes('脚踩仪表台'));
            assert.ok((await page.locator('#summary-codriver').getAttribute('class')).includes('alert'));
        }
        await screenshot(`04-${name}.png`);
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
    await page.route('**/api/live*', route => route.abort('failed'));
    await page.waitForFunction(() => document.querySelector('#live-status').textContent.includes('连接中断'));
    assert.ok((await page.locator('#status-dot').getAttribute('class')).includes('offline'));
    await screenshot('05-offline.png');
    await page.unroute('**/api/live*');
    await scenario('running', '正在推理');
    await page.locator('#live-image').waitFor({state:'visible'});
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth+2), false, 'mobile overflow');
    await screenshot('06-mobile-running.png');
    await page.evaluate(() => updateUI({...defaultState, frame_id:8, rear_passenger_count:2, codriver_present:true, codriver_abnormal:true,
        codriver_abnormal_type:'foot_on_dashboard'}, 'full', {
        rear_passenger_count:{state:'unknown', value:null}, rear_babyseat_count:{state:'reported', value:0},
        'codriver.present':{state:'reported', value:true}, 'codriver.danger':{state:'unknown', value:null}
    }));
    assert.equal(await page.locator('#sys-rear').textContent(), '—');
    assert.ok((await page.locator('#summary-rear').getAttribute('class')).includes('review'));
    assert.ok((await page.locator('#summary-rear .summary-state').textContent()).includes('—'));
    assert.ok((await page.locator('#abnormal-bar').getAttribute('class')).includes('review'));
    assert.ok((await page.locator('#abnormal-text').textContent()).includes('判断依据不足'));
    assert.deepEqual(errors, []);
    console.log('PASS: browser scenarios, observations/events, start/pause/resume/stop, frozen/offline states, occupancy, delete/reload, narrow screen');
    if (screenshotDir) console.log(`Screenshots: ${screenshotDir}`);
})().catch(error => {console.error(error);process.exitCode=1;}).finally(async () => {
    await browser?.close();
    child.kill();
});
