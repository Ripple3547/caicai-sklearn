# Skills 目录

此目录用于存放自定义 AI skill 文件（建议 `.md` 格式）。

你可以在这里放置给 AI 的额外指令、模板或参考资料。
插件后续版本将支持扫描本目录下的 `.md` 文件，并将其内容注入到对话的上下文（system prompt）中。

## 会话记忆目录结构

对话记忆存放在 `sessions/` 目录下：

```
<AI 文件夹>
├── sessions/
│   ├── index.json            # 会话索引（仅基本信息，轻量，始终加载）
│   └── session-<id>.json     # 单个会话的完整内容（消息 / 附件 / skill / 联网开关）
├── memory/                   # 长期画像记忆
│   ├── MEMORY.md             # 跨会话整理的总体画像
│   └── yyyy-mm-dd.md         # 当日记忆
└── skills/                   # 自定义 skill（当前为预留目录）
    └── README.md             # 本说明文件
```

- `index.json` 只保存每个会话的 id、标题、时间、消息数等基本信息，不含对话内容。
- 每个会话的完整内容独立存于 `session-<id>.json`，仅在打开该会话时才读取（懒加载）。
- `memory/MEMORY.md` 由插件在后台根据全部会话历史自动整理，也可手动编辑。

记忆文件路径：`../sessions/index.json`
