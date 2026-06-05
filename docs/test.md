# 测试文档

## 1. 用户管理

### 1.1 创建用户

创建用户需要提供用户名、邮箱和密码。

```python
def create_user(username: str, email: str, password: str):
    return User(username=username, email=email)
```

### 1.2 用户权限

用户权限分为三级：

| 角色 | 权限 | 说明 |
|------|------|------|
| 管理员 | 全部 | 可管理所有功能 |
| 编辑者 | 部分 | 可编辑内容 |
| 访客 | 只读 | 仅能查看 |

![权限配置界面](images/permission.png)

## 2. API说明

### 2.1 REST接口

所有API返回JSON格式，使用Bearer Token认证。
