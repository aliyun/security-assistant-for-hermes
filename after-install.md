# security-assistant-for-hermes 安装完成

## 必要配置

请在 `~/.hermes/.env` 中添加以下环境变量：

```
INSTALL_KEY=<your-install-key>
ENDPOINT_ADDR=<your-aps-endpoint>
```

## 验证

重启 Hermes 后，插件将自动加载并注册安全钩子。

查看已安装插件：
```
hermes plugins list
```

## 更多信息

请参阅 [README.md](README.md) 了解完整配置和功能说明。
