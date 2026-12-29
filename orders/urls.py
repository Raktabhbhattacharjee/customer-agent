from django.urls import path

from . import views

app_name = "orders"

urlpatterns = [
    path("login/", views.login_view, name="login"),
    path("signup/", views.signup_view, name="signup"),
    path("logout/", views.logout_view, name="logout"),
    path("switch-workspace/<str:mode>/", views.switch_workspace, name="switch_workspace"),
    path("", views.dashboard, name="dashboard"),
    path("chat/", views.agent_chat, name="agent_chat"),
    path("account/", views.account_view, name="account"),
    path("orders/", views.order_list, name="order_list"),
    path("orders/create/", views.order_create, name="order_create"),
    path("orders/<str:order_number>/", views.order_detail, name="order_detail"),
    path("orders/<str:order_number>/cancel/", views.order_cancel, name="order_cancel"),
    path("orders/<str:order_number>/status/", views.order_update_status, name="order_update_status"),
    path("products/", views.product_list, name="product_list"),
    path("products/create/", views.product_create, name="product_create"),
    path("products/<int:pk>/update/", views.product_update, name="product_update"),
    path("refunds/", views.refund_inbox, name="refund_inbox"),
    path("refunds/create/", views.refund_create, name="refund_create"),
    path("refunds/<str:request_number>/update/", views.refund_update, name="refund_update"),
    path("knowledge-base/", views.knowledge_base_dashboard, name="knowledge_base"),
    path("knowledge-base/upload/", views.knowledge_doc_upload, name="knowledge_doc_upload"),
    path("knowledge-base/<int:pk>/action/", views.knowledge_doc_action, name="knowledge_doc_action"),
    path("agent-logs/", views.agent_logs_dashboard, name="agent_logs"),
    path("api/search/", views.search_api, name="search_api"),
    path("api/chat/", views.chat_api, name="chat_api"),
    path("api/chat/new/", views.new_chat_api, name="new_chat_api"),
]
