"""Gắn một runtime Colab đang chạy (ví dụ tạo từ web) vào state của colab CLI dưới tên cho trước."""
import sys

from colab_cli.common import state
from colab_cli.state import SessionState


def main():
    """argv: <name> <endpoint>. In các assignment của tài khoản, thêm SessionState nếu thấy endpoint."""
    name, endpoint = sys.argv[1], sys.argv[2]
    found = None
    for a in state.client.list_assignments():
        print("assignment:", a.endpoint, a.accelerator.value)
        if a.endpoint == endpoint:
            found = a
    if found is None:
        print("không thấy endpoint", endpoint)
        return
    info = found.runtime_proxy_info
    state.store.add(SessionState(name=name, token=info.token, url=info.url, endpoint=found.endpoint,
                                 token_expires_at=info.expires_at(), variant=found.variant.name,
                                 accelerator=found.accelerator.value, machine_shape=found.machine_shape.name))
    state.history.log_event(name, "session_created", {"endpoint": found.endpoint, "adopted": True})
    print("đã thêm", name, "->", found.endpoint)


main()
