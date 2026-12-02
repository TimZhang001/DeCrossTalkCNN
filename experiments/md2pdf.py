# -*- coding: utf-8 -*-
"""把简明版实验报告 Markdown 转为 PDF（无 pandoc 依赖）。

思路：自带的轻量 md→HTML 转换（覆盖本报告用到的语法：标题/段落/表格/列表/
代码块/引用/图片/粗体/行内代码/链接），图片以 base64 内嵌；
然后用 Edge 无头模式打印为 A4 PDF。

用法（在仓库根目录执行）:
    python experiments/md2pdf.py [md 路径]
默认: doc/实验报告_三数据集_简明版.md -> 同名 .pdf
"""
import base64
import html
import os
import pathlib
import re
import subprocess
import sys

EDGE_CANDIDATES = [
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
]

CSS = """
@page { size: A4; margin: 15mm 13mm 17mm; }
body { font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
       font-size: 10.5pt; line-height: 1.65; color: #222; }
h1 { font-size: 20pt; margin: 0 0 8pt; color: #0D47A1; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; color: #0D47A1;
     border-bottom: 1.4px solid #1565C0; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; color: #1565C0; }
p { margin: 4pt 0; }
blockquote { background: #F5F7FA; border-left: 3px solid #90A4AE;
             margin: 8pt 0; padding: 6pt 10pt; color: #455A64; font-size: 9.5pt; }
code { background: #ECEFF1; padding: 0 2pt; border-radius: 2pt;
       font-family: Consolas, "Courier New", monospace; font-size: 9.2pt; }
pre { background: #263238; color: #ECEFF1; padding: 8pt 10pt; border-radius: 3pt;
      font-size: 8.8pt; line-height: 1.5; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; color: inherit; padding: 0; font-size: 8.8pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; font-size: 9.3pt;
        page-break-inside: avoid; }
th, td { border: 0.6pt solid #B0BEC5; padding: 3pt 5pt; text-align: left;
         vertical-align: top; }
th { background: #E3F2FD; }
figure { margin: 8pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 108mm; }
figcaption { font-size: 9pt; color: #607D8B; margin-top: 2pt; }
hr { border: none; border-top: 0.6pt solid #CFD8DC; margin: 10pt 0; }
a { color: #1565C0; text-decoration: none; }
ul, ol { margin: 4pt 0 4pt 16pt; padding: 0; }
li { margin: 2pt 0; }
"""


def inline(text):
    """行内格式：先保护 `code`，再转义，再处理 **bold** 与 [link](url)。"""
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return f'\x00{len(codes) - 1}\x00'

    text = re.sub(r'`([^`]+)`', keep, text)
    text = html.escape(text, quote=False)
    text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', text)

    def restore(m):
        return '<code>' + html.escape(codes[int(m.group(1))], quote=False) + '</code>'

    return re.sub(r'\x00(\d+)\x00', restore, text)


def split_row(line):
    return [c.strip() for c in line.strip().strip('|').split('|')]


def convert(md_path):
    lines = open(md_path, encoding='utf-8').read().splitlines()
    base = os.path.dirname(os.path.abspath(md_path))
    out, i, n = [], 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        # 代码块
        if s.startswith('```'):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith('```'):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append('<pre><code>' + html.escape('\n'.join(buf)) + '</code></pre>')
            continue
        # 标题
        m = re.match(r'^(#{1,6})\s+(.*)$', s)
        if m:
            lvl = len(m.group(1))
            out.append(f'<h{lvl}>{inline(m.group(2))}</h{lvl}>')
            i += 1
            continue
        # 分隔线
        if s in ('---', '***'):
            out.append('<hr>')
            i += 1
            continue
        # 图片
        m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', s)
        if m:
            alt, src = m.group(1), m.group(2)
            if not src.startswith(('http', 'data:')):
                p = os.path.join(base, src)
                src = 'data:image/png;base64,' + base64.b64encode(
                    open(p, 'rb').read()).decode()
            out.append(f'<figure><img alt="{html.escape(alt)}" src="{src}">'
                       f'<figcaption>{inline(alt)}</figcaption></figure>')
            i += 1
            continue
        # 表格
        if s.startswith('|') and i + 1 < n and re.match(r'^\|[\s:\-|]+\|$', lines[i + 1].strip()):
            header = split_row(s)
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith('|'):
                rows.append(split_row(lines[i].strip()))
                i += 1
            body = ''.join('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>'
                           for r in rows)
            out.append('<table><thead><tr>' +
                       ''.join(f'<th>{inline(c)}</th>' for c in header) +
                       '</tr></thead><tbody>' + body + '</tbody></table>')
            continue
        # 引用
        if s.startswith('>'):
            buf = []
            while i < n and lines[i].strip().startswith('>'):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            out.append('<blockquote>' +
                       '<br>'.join(inline(x) for x in buf if x) + '</blockquote>')
            continue
        # 列表
        m = re.match(r'^(\s*)([-*]|\d+\.)\s+(.*)$', line)
        if m:
            ordered = bool(re.match(r'^\d+\.', m.group(2)))
            items = []
            while i < n:
                m2 = re.match(r'^(\s*)([-*]|\d+\.)\s+(.*)$', lines[i])
                if m2:
                    items.append(m2.group(3))
                    i += 1
                elif lines[i].startswith((' ', '\t')) and lines[i].strip():
                    items[-1] += ' ' + lines[i].strip()
                    i += 1
                else:
                    break
            tag = 'ol' if ordered else 'ul'
            out.append(f'<{tag}>' +
                       ''.join(f'<li>{inline(x)}</li>' for x in items) + f'</{tag}>')
            continue
        # 段落
        buf = [s]
        i += 1
        while i < n and lines[i].strip() and not re.match(
                r'^(#{1,6}\s|\||>|```|[-*]\s|\d+\.\s|---)', lines[i].strip()):
            buf.append(lines[i].strip())
            i += 1
        out.append('<p>' + inline(' '.join(buf)) + '</p>')
    return '\n'.join(out)


def find_edge():
    for p in EDGE_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit('未找到 Edge，无法打印 PDF')


def main():
    md = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        'doc', '实验报告_三数据集_简明版.md')
    md = os.path.abspath(md)
    html_path = os.path.splitext(md)[0] + '.html'
    pdf_path = os.path.splitext(md)[0] + '.pdf'
    body = convert(md)
    page = ('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<title>{html.escape(os.path.basename(md))}</title>'
            f'<style>{CSS}</style></head><body>{body}</body></html>')
    with open(html_path, 'w', encoding='utf-8') as fh:
        fh.write(page)
    edge = find_edge()
    uri = pathlib.Path(html_path).as_uri()
    cmd = [edge, '--headless=new', '--disable-gpu', '--no-first-run',
           '--no-pdf-header-footer', '--print-to-pdf-no-header',
           '--virtual-time-budget=8000', f'--print-to-pdf={pdf_path}', uri]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180,
                       encoding='utf-8', errors='replace')
    if not os.path.isfile(pdf_path):
        print(r.stdout)
        print(r.stderr)
        raise SystemExit('PDF 生成失败')
    print('[html]', html_path)
    print('[pdf] ', pdf_path, f'{os.path.getsize(pdf_path) / 1024:.0f} KB')


if __name__ == '__main__':
    main()
