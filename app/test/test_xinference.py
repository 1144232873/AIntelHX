from backend.service.model_management.xinference_tools.manager import list_running_models, get_model_registrations, \
    get_client, main


def test_list_running_models():
    xf_url = "http://192.168.1.51:9997"
    client = get_client(xf_url)
    print(list_running_models(client))


def test_get_model_registrations():
    xf_url = "http://192.168.1.51:9997"
    client = get_client(xf_url)
    regs = get_model_registrations(client)
    print(regs)


if __name__ == "__main__":
    # test_list_running_models()
    # test_get_model_registrations()
    main()
